# Phase A cluster tasks: QRS against the 3D TDSE, argon's plateau and the Coulomb tail, a live SCID-TDSE cell, the engine harness on a GPU (library 2.20.0; returned 2026-10-14)

Status: **returned 2026-10-14 (delivered 2026-10-18), completed by round 10's supplement (S7 and S8, returned
2026-10-22) and integrated in release 2.23.0** (item C0.1 of `docs/engine_roadmap_phase_c.md`). Princeton Della, 13–14
October, 187.5 core-h, from the bundle of library 2.20.0 (`phaseA_claude_code_prompt.md`). Every task has an output, no
task failed, and every stop check of the prompt passed. The bundle's own merge (`phase_a_workers.py merge`), run again
with library 2.22.0 on the returned files, reproduces `summary_phase_a.json` to 10⁻⁹ relative. The raw extracts are in
`docs/data/phase_a` (`docs/phase_a_extract.py`, the deposit `cluster-phase-a-results`); `docs/round10_supp_analysis.py`
takes Phase A's results with S7 and S8 into the record `cluster_phase_a` (9 checks: 6 pass, 3 recorded failures) and
the cells `qrs-3d-harmonics`, `3d-qprop-harmonics`, `qrs-3d-photoelectron-plateau-coulomb` and `scid-3d-live`.

## Summary

| Cell | Decision | Value | Tolerance | What follows |
|---|---|---|---|---|
| `qrs-3d-harmonics` (PA-2 with S7) | **inconsistent** | 7 usable configurations, 3.42–4.57 dB rms | 3 dB rms | final: S7 made He 1600 nm at 3 × 10¹⁴ usable (4.03 dB); Ar 1600 nm at 0.8 × 10¹⁴ stays unusable (Qprop 1.13 dB from the converged native runs) |
| `3d-qprop-harmonics` (PA-2 with S7) | **inconsistent** | native against Qprop 0.28–0.94 dB, 1.13 dB for Ar 1600 nm at 0.8 × 10¹⁴ | 1 dB rms | a code-to-code difference that neither l_max nor dt explains (open) |
| `qrs-3d-photoelectron-plateau-coulomb` (PA-3 with S8) | **inconsistent** | on the corrected grid (S8) 8.58, 7.04 and 5.53 at x = 0.35, 0.5 and 0.7 (Phase A's grid: 16.5, 7.03, 7.79) | factor 3 | final (the R = 80 partners within 1 %); the cut at 10 a.u. leaves 19.7, 9.2, 6.7 |
| `scid-3d-live` (PA-4) | **consistent** | ≤ 0.074 dB rms; ground-state population within 3.2 × 10⁻⁴ | 1 dB, 1 % | final |
| PA-1 (no cell) | checks pass | full A100: Krylov step 74.1×, batched 3D TDSE 12.5× | — | final; the full-A100 timings are in `docs/performance.md` |

## PA-1: the engine harness on a GPU

The first job ran on a MIG slice (A100 80GB PCIe, 3g.40gb); the operator repeated it on a full A100
(`--constraint=gpu80`). On both, the JAX engines agree between the GPU and the node's CPU far inside the stated limits:
the Krylov step within 3.9 × 10⁻¹⁴ (limit 10⁻¹⁰) and the batched dipoles within 1.2 × 10⁻¹³ (limit 10⁻⁹). At the
largest sizes, the full A100 runs the fixed Krylov step (n = 10⁶) in 0.0163 s against 1.204 s on the CPU (74.1×) and
the batched 3D TDSE in 1.108 s against 13.81 s (12.5×). The MIG slice gave 39.5× and 11.9×. The full-A100 numbers
are the ones `docs/performance.md` takes.

## PA-2: harmonics of He and Ar against the QRS-corrected SFA (`qrs-3d-harmonics`)

Every native run ends with `norm_final` ≤ 1 and a depletion below 0.08. Six of the eight configurations are usable
under the stated rule (partners within 1 dB rms, native and Qprop within 1 dB rms), and every one of the six lies above
3 dB. **The cell is inconsistent.**

| Configuration | N_c | QRS (dB rms) | plain SFA | phase rms, QRS (rad) | partners (dB) | Qprop against native (dB) | usable |
|---|---|---|---|---|---|---|---|
| He 800 nm, 4 × 10¹⁴ | 64.6 | 4.06 | 5.86 | 1.60 | — | 0.28 | yes |
| He 800 nm, 6 × 10¹⁴ | 89.0 | 4.47 | 5.68 | 1.49 | l_max 0.18, dt 0.06 | 0.89 | yes |
| He 1600 nm, 2 × 10¹⁴ | 226.8 | 4.19 | 4.85 | 1.95 | — | 0.76 | yes |
| He 1600 nm, 3 × 10¹⁴ | 324.4 | 4.03 | 4.45 | 1.72 | **l_max 1.21** | 0.96 | **no** |
| Ar 800 nm, 1.5 × 10¹⁴ | 28.5 | 4.57 | 12.14 | 0.63 | — | 0.71 | yes |
| Ar 800 nm, 2 × 10¹⁴ | 34.5 | 4.16 | 10.85 | 1.55 | l_max 0.04 | 0.62 | yes |
| Ar 1600 nm, 0.8 × 10¹⁴ | 98.4 | 4.16 | 6.89 | 1.78 | — | **1.10** | **no** |
| Ar 1600 nm, 1.2 × 10¹⁴ | 137.4 | 3.42 | 5.89 | 1.81 | l_max 0.33, dt 0.08 | 0.79 | yes |

**Where the difference comes from.** QRS lowers the rms below the plain SFA's in every configuration, most for argon at
800 nm (12.1 → 4.6 and 10.9 → 4.2 dB). Two features carry most of what remains (computed here from the merge's
per-order differences; they are diagnostics and do not change the decision):

- **The first two orders above the threshold.** In every configuration 3D lies 9–21 dB above the QRS-corrected SFA at
  one of them (He 800 nm at 6 × 10¹⁴: +15.3 and +11.1 dB at H17 and H19). Without them the rms is 2.45–3.66 dB: within
  3 dB at He 800 nm 4 × 10¹⁴ and Ar 800 nm at both intensities, still above it at the other three.
- **A tilt across the plateau.** The difference falls with the order by 0.4–7.6 dB per ten orders (largest for argon at
  800 nm, whose plateau spans only 9–12 orders). Without the tilt and the first two orders the rms is 1.1–3.1 dB.

So the QRS-corrected SFA misses the near-threshold harmonics and the slope of the plateau. It does not miss its shape
order by order. Both point to the SFA's returning wave packet, not to the recombination step that QRS replaces. The
QRS phases do not track 3D: the circular rms after a straight line in the order is 0.6–2.0 rad, no better than the
plain SFA's. Argon's Cooper minimum, the order of the smallest 3D/SFA ratio against that of |C|², lies at H25 against
H25 and H29 against H27 at 800 nm, and at H53 against H53 and H49 against H53 at 1600 nm.

**The two configurations Phase A could not use.**
- **He 1600 nm, 3 × 10¹⁴ W/cm².** The l_max partner (250 against 200) changes the peaks by 1.21 dB. Qprop at l_max 200
  lies 0.96 dB from the l_max 200 run and 1.10 dB from the l_max 250 run, so l_max is not converged in either code.
  Helium at 3 × 10¹⁴ has the largest cutoff of the set (N_c = 324); the other l_max partner at 1600 nm (Ar at 1.2 ×
  10¹⁴, N_c = 137) moved the peaks by 0.33 dB.
- **Ar 1600 nm, 0.8 × 10¹⁴ W/cm².** Qprop and native differ by 1.10 dB. Halving Qprop's time step changed Qprop by
  0.10 dB, so it is not Qprop's step. Neither code has a partner at this intensity. At 1.2 × 10¹⁴ the native partners
  moved the peaks by 0.33 dB (l_max) and 0.08 dB (dt), and Qprop agreed within 0.79 dB.

S7 runs what decides both: a native partner at l_max 312 and Qprop at l_max 250 for helium, and native partners at
l_max 150 and dt/2 and Qprop at l_max 150 for argon. The cell's decision cannot change, because a usable configuration
above 3 dB already exists. S7 completes the table of eight.

**Qprop at 1600 nm.** Its first time step (0.05 a.u.; 0.03 for He at 3 × 10¹⁴) was not converged at 1600 nm: halving
it changed He 1600 nm at 2 × 10¹⁴ by 1.05 dB, and a quarter step moved the half-step run by a further 0.27 dB. The
operator ran all four 1600 nm configurations at dt/2, which are the results above. With the first step only five
configurations were usable.

## PA-3: argon's plateau with the Coulomb tail (`qrs-3d-photoelectron-plateau-coulomb`)

Every closed-shell yield is at most 1 (the largest 0.325). The full-potential runs reproduce R8-2's plateau measure
(0.99993, 0.99997 and 0.99991 of it), and the l_max partner (× 1.5 at x = 0.5 with the cut at 20 a.u.) changes the
measure by 0.13 %.

| x (of 4.25 × 10¹⁴ W/cm²) | 4–8 Up over 0–2 Up: full / cut 40 / cut 20 | SFA (round 8) | QRS factor | **cut 20 over SFA × QRS** | full over cut 40 | full over cut 20 |
|---|---|---|---|---|---|---|
| 0.35 | 1.174 / 1.210 / 1.292 × 10⁻² | 1.113 × 10⁻³ | 0.703 | **16.5** | 0.970 | 0.909 |
| 0.5 | 2.504 / 1.942 / 3.025 × 10⁻³ | 5.84 × 10⁻⁴ | 0.736 | **7.03** | 1.289 | 0.828 |
| 0.7 | 2.559 / 1.933 / 2.279 × 10⁻³ | 2.36 × 10⁻⁴ | 1.239 | **7.79** | 1.324 | 1.123 |

**The decision as stated: inconsistent** at all three intensities (the largest log₁₀ ratio 1.22 against log₁₀ 3 =
0.48). The Coulomb tail beyond 20 or 40 a.u. changes the measure by at most 32 %, so it does not explain the factor
7–16. That answers the question PA-3 was built to ask.

**Where the SFA falls short.** Compare round 8's SFA of the same pulses (Tong–Lin core, depletion,
`docs/data/round8/local/r8_2_sfa.npz`) with the 3D axis spectrum with the cut at 20 a.u., both normalized to their
electrons below 1 Up. The 3D spectrum then holds 4–5 times the SFA's electrons at 1–2 Up and 11–40 times at 3–6 Up.
The QRS factor, the exact backscattering cross-section over the Born one, is 0.70–1.24: the factor is in the returning
electrons, not in their last collision.

**The grid has R10-2's fault.** PA-3 took R10-2's settings: the surface at 60 a.u. and `auto_grid`'s absorber from
100 a.u. That is 40 a.u. beyond the surface, while the electron's excursion 2E₀/ω² is 40.1, 47.9 and 56.7 a.u. at
x = 0.35, 0.5 and 0.7. An electron that crosses the surface outward can then be absorbed before it returns through
it, which tSURFF does not allow. Round 10 found that this grid moved argon's plateau height by up to +141 % against a
partner (R10-2, `docs/cluster_round10.md`), and the l_max partner cannot see it. The decision is therefore not final.
**S8** repeats PA-3 on S2's grid: the absorber at least 2.5 quiver amplitudes E₀/ω² beyond the surface (120 and
140 a.u. at R = 60), l_max 150. S2's own full-potential runs supply the full-potential member. It adds an R = 80
partner of the cut at 20 a.u. and a cut at 10 a.u., which says whether the potential between 5 and 20 a.u. (the
returning electron's Coulomb focusing) carries the factor. The 3p energy moves by only 2 × 10⁻⁵ relative with that
cut.

## PA-4: SCID-TDSE against the native solver (`scid-3d-live`)

SCID-TDSE (MBI-Theory/scid-tdse, commit 4efacf32) was built with gfortran 11.5 and reference LAPACK. It has no
length-gauge propagator, so it ran in the velocity gauge, which is equivalent at convergence. Its log-uniform grid
diverged at 2.5 × 10¹⁴ W/cm², so it used a uniform grid with dr = 0.2: 1,000 points and l_max 60 at 1.0–2.0 × 10¹⁴,
1,250 points and l_max 100 at 2.5 × 10¹⁴.

| I (W/cm²) | native against SCID (dB rms, H9–N_c) | P_ground native | P_ground SCID | relative difference | SCID against the stored Qprop spectra (dB) |
|---|---|---|---|---|---|
| 1.0 × 10¹⁴ | 0.024 | 0.98384 | 0.98386 | 1.5 × 10⁻⁵ | 0.025 |
| 1.5 × 10¹⁴ | 0.043 | 0.91495 | 0.91499 | 3.9 × 10⁻⁵ | 0.039 |
| 2.0 × 10¹⁴ | 0.074 | 0.79334 | 0.79348 | 1.8 × 10⁻⁴ | 0.054 |
| 2.5 × 10¹⁴ | 0.041 | 0.64173 | 0.64193 | 3.2 × 10⁻⁴ | 0.058 |

**Consistent.** At 2.5 × 10¹⁴, dt/2 changes the peaks by 2.4 × 10⁻⁴ dB and P_ground by 6 × 10⁻⁶. The operator asked
whether the l_max 150 partner really ran at l_max 150, because its P_ground equals the l_max 100 run's to 13 digits.
The returned arrays settle it. The partner's acceleration differs from the l_max 100 run's by 8.9 × 10⁻¹¹ and its
dipole by 3.6 × 10⁻⁸ (relative maxima), its wall time grew from 12.0 to 16.0 ks, and its metadata records l_max 150.
It is a different computation whose population above l = 100 is negligible, and nothing reruns.

## What ran again: round 10's supplement (returned 2026-10-22)

| Id | From | Runs | Outcome |
|---|---|---|---|
| S7 | PA-2 | He 1600 nm 3 × 10¹⁴: native l_max 312 and Qprop l_max 250; Ar 1600 nm 0.8 × 10¹⁴: native l_max 150 and dt/2 and Qprop l_max 150 | helium usable (partner 0.89 dB, Qprop 0.94 dB; QRS 4.03 dB); argon's native runs converged (0.10 and 0.04 dB) but Qprop 1.13 dB from them (1.10 at l_max 120): not usable. The cell is complete with seven configurations and stays inconsistent |
| S8 | PA-3 | the cuts at 40, 20 and 10 a.u. on S2's grid at x = 0.35, 0.5, 0.7, the cut at 20 a.u. with R = 80 at 0.5 and 0.7 | cut 20 over SFA × QRS 8.58, 7.04, 5.53, the R = 80 partners −0.05 and −0.63 %: inconsistent and decided; cut 10: 19.7, 9.2, 6.7, so the potential beyond 10 a.u. does not carry the factor, which lies in the SFA's returning electrons |

The checks were stated in `docs/cluster_round10_supp.md`, sections S7 and S8, before the runs. With the converged 3D
heights of S2, round 8's plateau cell re-scored with QRS (`qrs-3d-photoelectron-plateau`) gives 10.2, 5.8 and 5.2.
Phase B's runs add two readings of the same gap: TDCIS with interchannel coupling moves argon's plateau by at most 25 %
from the SAE's (PB-2, cell `tdcis-argon-sae-plateau`), and classical orbits, which follow each returning electron in the
ionic potential, reach the converged 3D plateau within a factor 1.2–2.5 with the full Tong–Lin potential and 0.50–0.95
with its tail screened at 1 a.u. (PB-5, cell `coulomb-orbits-argon-plateau`). The deficit therefore lies in the SFA's
returning wave packet, which neither the elastic step (QRS), nor the tail beyond 10 a.u. (S8), nor interchannel
coupling (PB-2) changes.

## What remains

- Argon at 1600 nm and 0.8 × 10¹⁴ W/cm²: native and Qprop differ by 1.1 dB with both converged in l_max and dt. Both
  absorbed over 100 a.u. from three quiver amplitudes; cluster round 11 (R11-7) runs both codes with an absorber 200
  a.u. wide (a third code such as SCID-TDSE in the velocity gauge for argon's Tong–Lin potential if they still differ).
- The harmonic cell's 3.4–4.6 dB: the near-threshold orders and the plateau's tilt, which QRS does not correct (a
  Coulomb-corrected returning wave packet; Phase C, C0.3).
- The plateau gap of 5–10 against QRS, which classical orbits in the ionic potential close to within a factor 2.5: a
  quantum-orbit treatment of the hard recollisions with the full potential would score it. Release 2.24.0 (C0.3) gave
  the quantum orbits a uniform sum at folds; on hydrogen's map the gap lies in the energetic electrons, not at caustics,
  and SCTS-QI with a TDSE inner region is next (2.25.0).

## Operational lessons for later rounds

- **GPUs on Della.** A request for one GPU can land on a MIG slice: ask for a whole A100 with `--constraint=gpu80`
  when the timing is the result.
- **Qprop at 1600 nm.** The time step of 800 nm does not converge at 1600 nm in the length-gauge driver. Run 1600 nm at
  dt/2 and check that against dt/4 once.
- **Runtime estimates of tSURFF tasks.** PA-3's estimates were 1.5–1.9 times low because they scaled only the pulse.
  The 600 a.u. of field-free propagation and the tSURFF stage belong in the estimate, as round 10's measured costs
  now include them. PA-2's and PA-4's estimates were 5 times high.
- **The environment check needs every optional dependency it smoke-tests.** Phase A's first check failed only because
  JAX was missing from the CPU environment.
- **SCID-TDSE's log-uniform grid** diverged at 2.5 × 10¹⁴ W/cm² for hydrogen at 800 nm (its own grid test flags the
  junctions). Use the uniform grid.

## Returned files

The report and `summary_phase_a.json` (with the two earlier merges), the outputs of `results_phase_a/` without PA-3's
surface records (1.29 GB, kept on the cluster), the task lists and costs, `commands_phase_a.log`, the Qprop driver
(`qprop/pa2_driver`, `qprop/pa2_qprop.py`) and the SCID-TDSE backend with their build logs. The outputs that S7 builds on
are in round 10's supplement bundle (`reference/phase_a/`, with their SHA-256 in `MANIFEST.json`).
