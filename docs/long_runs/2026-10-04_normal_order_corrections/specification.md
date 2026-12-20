# Long-running simulations for Pillar A (round 6)

Collected while Pillar A is implemented (library 2.4.52 onward). Each task names its prerequisite in the library; a bundle is prepared when the prerequisites exist.

## R6-1. The non-classical (normal-order) correction to the BSV clamp at production statistics (A1.5)

**Purpose.** It answers whether the normal-order correction changes the clamp level or c by more than the node uncertainty. This closes R2(iii) of the paper for its main observable. A preview with 8 shots gives 2–7×10⁻¹⁰ relative at 0.5 I_sat.

**Runs.** Route `wigner+moyal`, order 1, observable `spectrum` (full spectrum, for the −25 dB end of the corrected ensemble), Richardson levels 2, truncation term on 8 samples.

| Case | Means | Samples | SFA runs per mean | Cost |
|---|---|---|---|---|
| model: hydrogen, 800 nm, 8 cycles, ADK and exact + PPT | 0.35, 0.5, 0.7 I_sat | 96 stratified W samples | 96 × 9 + 8 × 81 ≈ 1,500 at 1.5–2 s | about 0.8 core-h per mean; about 5 core-h in all |
| experiment-facing: argon, 1600 nm, 13 cycles, closed shell + PPT | 0.35, 0.5, 0.7 I_sat | 96 | ≈ 1,500 at about 30 s | about 12.6 core-h per mean; about 38 core-h |

**Prerequisites.** The samplers exist (2.5.0: `method="stratified"` (Latin hypercube) or `"importance"` for the tail). A worker script is still needed.

## R6-2. Few-photon reference check: Wigner + Moyal against the exact Fock engine with the 1D TDSE (A1.4, IC)

**Purpose.** Validate the expansion order by order where it is not negligible. Use the `qedhhg.SingleModeQED` problem (a 1D model atom coupled to a quantized driver mode on a two-dimensional grid) with displaced squeezed drivers of α₀ = 1–4 and squeezing 0–0.5:
- the reference: the exact harmonic amplitudes ⟨d_q⟩ (`qed_exact_amplitudes`);
- the routes: `wigner+moyal` and `husimi+moyal` at orders 0–2 with `QEDSemiclassicalResponse` and `qed_phase_space` (order 0 is the multi-trajectory Ehrenfest average of the reference);
- the comparison: H3, H5 and H7.

**Runs.**
- Routes: about 128 stratified W samples × (1 + 8 + 81) semiclassical runs per state, at about 0.5 s each at the default grid: about 1.6 core-h per state.
- Reference: one grid propagation per state (300 electron × 256 photon points, about 9,000 steps; minutes to an hour, depending on the photon grid).
- About 12 states (α₀, squeezing): about 20–30 core-h in all.

**Prerequisites.** The adapter and the step rule exist (2.5.0). A worker script is still needed.

## R6-3. Harmonic-order entanglement and squeezing under BSV (A1.2)

**Purpose.** The harmonic state as a Gaussian mixture (local Jacobians on W samples), with logarithmic negativity and squeezing per pair of orders and their error bars.

**Runs.**
- SFA: 96 samples × 9 evaluations per point, local.
- 1D TDSE: about 860 runs at about 30 s per point, about 7 core-h per point; 6 points, about 40 core-h.

**Prerequisites.** `theory.harmonic_state.harmonic_mixture` (2.5.0); a worker script.

## R6-4. Positive-P against Wigner + Moyal for the SFA (A2.2, IC)

**Purpose.** The plan's reference check of the positive-P route. The route is exact in expectation, and the SFA without depletion is continued analytically to complex fields (`semiclassical.sfa_complex`; real section 10⁻¹², holomorphy 10⁻⁷ in the local checks).
- Compare it with `wigner+moyal` at order 2 for squeezed-vacuum drivers of n̄ = 1, 2, 4 and 16, with a field per photon chosen so that the classical peak field is about 0.05 a.u. (strong-field regime, normal-order corrections visible).
- Observables: the harmonic intensities H3–H11 (8 cycles, 200 samples per cycle).
- Acceptance: agreement within the combined errors where the Moyal truncation ratio is below 5 %; elsewhere, the size of the disagreement against the reported truncation estimate.

**Runs.**

| Route | Per state | Cost |
|---|---|---|
| positive-P (`sfa_positive_p_functional`) | 10⁵ samples, two kernel calls each, about 0.3 s per call; heavy tails expected, so the diagnostics of `phasespace.diagnostics` are reported | about 17 core-h |
| `wigner+moyal`, order 2 | 2,000 stratified samples × (1 + 8 + 81) SFA runs at about 0.15 s | about 7.5 core-h |

Four states: about 100 core-h.

**Prerequisites.** Done (2.5.4). A worker script remains. Depletion is not continued (the tunnelling rate depends on |E|), so this check is for the SFA without depletion.

## R6-5. Open electron–field dynamics of the few-mode QED engine (A3.2)

**Purpose.** What the closed engine's treatment of ionization (an absorbing mask, with the absorbed norm discarded) and of photon collection leaves out. Three comparisons, for the harmonic photon numbers, g²(0) of each harmonic and the two-mode correlation and entanglement measures:
- unconditioned (ionized trajectories kept through the sink, their photon state carried to the end of the pulse) against conditioned on no ionization;
- both against the closed engine's normalized result;
- the effect of photon loss κ (collection efficiency) on the squeezing and entanglement measures.

Use `open_systems.qed_adapter.OpenHarmonicQED.trajectories`. Locally it agrees with the closed engine to 10⁻¹⁵ at κ = 0, and its sink fraction matches the absorbed norm.

**Runs.**
- Grid: 120 a.u. at 0.4 a.u. spacing (300 points), Fock cutoff 3, dt 0.05, 4 and 8 cycles, intensities 1, 2 and 3 × 10¹⁴ W/cm², κ = 0 and two values.
- One trajectory costs about one closed propagation (10–60 s).
- 2,000 trajectories per setting × about 6–8 settings: about 200 core-h.
- Trajectories are independent, so the job splits over cores by seed.

**Prerequisites.** Done (2.5.6). A worker script remains.

## R6-6. The clamp factor by orbit branch (A4.1 diagnostic)

**Purpose.** The orbit-level clamp theory (`semiclassical.clamp_theory`) reproduces the point-to-point variation of c, but its absolute c is about 19 % low.
- The spectral envelope is ruled out as the cause (2.5.8).
- Restricting the SFA to short orbits lowers c at H, 800 nm, 8 cycles, ADK from 1.332 to 1.273.
- Compute c from short orbits only and from long orbits only (smooth excursion-time partition, `semiclassical.sfa.orbit_partition`) at the 14 stored single-mode points up to 100 cycles, each with its own stored settings.

**Runs.** 28 tasks (14 points × 2 branches). The weighted kernel scales with the square of the pulse length, so 8-cycle points take about a minute and 100-cycle points about 3 h each: about 15 core-h. The 300- and 1000-cycle points are left out (hundreds of core-h each).

**Prerequisites.** Done (worker `r6_6` in the bundle; the stored settings come from `reference/r1_universality.json`).

## R6-7. The clamp factor with the peak-envelope end measure (robustness of c)

**Purpose.** The stored c values use the −25 dB end against the median of the dense, smoothed log spectrum in [H11, N_c(⟨I⟩)]. That median includes the valleys between harmonics, so it depends on spectral fine structure; the orbit-model tests of 2.5.9 show the dependence.
- Recompute c with the end measured on the odd-harmonic peak envelope (`clamp_factor(end_measure="peak-envelope")`) at the 22 stored points up to 300 cycles: the 16 single-mode points and the 6 multimode points at 8 cycles.
- A local check gave 1.299 against 1.332 at H, 800 nm, 8 cycles, ADK (−2.5 %).
- The question for the paper: does the range c = 1.2–1.7 hold under both measures, in particular for the long pulses?

**Runs.** 22 tasks. The 8-cycle points take 1–2 min, 32 cycles about 25 min, 100 cycles about 3.5 h and 300 cycles about 30 h each: about 70 core-h. The 1000-cycle points are left out (several hundred core-h each).

**Prerequisites.** Done (2.5.9; worker `r6_7`).

## Bundle

`cluster_bundle_round6.zip` (library 2.5.10, `ultrafastq_v2_79.zip`) contains:
- the workers for all seven tasks, which skip finished outputs and write atomically;
- the task lists, split by expected runtime;
- `submit_round6.sh`: submits the three arrays with their time limits, and a merge job that runs after them;
- an environment check (one smoke run per task), a report template, and `CLAUDE_CODE_CLUSTER_PROMPT_ROUND6.md` (the complete procedure: setup, check, calibration, submission, triage, merge, report, what to return).

| Class | Time limit | Array tasks | Estimated core-h |
|---|---|---|---|
| short | 4 h | 866 | ~475 |
| medium | 16 h | 70 | ~230 |
| long (the two 300-cycle R6-7 points) | 72 h | 2 | ~70 |
| total | | 938 | ~775 |

| Task | Array tasks | Estimated core-h |
|---|---|---|
| R6-1 | 64 | ~80 |
| R6-2 | 48 | ~150 |
| R6-3 | 16 | ~10 |
| R6-4 | 400 | ~130 |
| R6-5 | 360 | ~290 |
| R6-6 | 28 | ~40 |
| R6-7 | 22 | ~80 |

The estimates come from local timings and are deliberately conservative. The prompt asks for a calibration on the cluster before the full submission.

## Log

| Date | Change |
|---|---|
| 2026-09-27 | created with library 2.4.52 (Pillar A stage 1); R6-1 to R6-3 defined, prerequisites listed |
| 2026-09-27 | 2.5.0: the prerequisites of R6-1 (samplers), R6-2 (QED adapter, step rule) and R6-3 (harmonic mixture) exist; only worker scripts and the bundle remain |
| 2026-09-27 | 2.5.4: R6-4 added (positive-P against Wigner + Moyal for the SFA without depletion; about 100 core-h) |
| 2026-09-27 | 2.5.6: R6-5 added (open electron–field dynamics; about 200 core-h) |
| 2026-09-27 | 2.5.7: `cluster_bundle_round6.zip` built (workers for R6-1 to R6-5, 888 tasks, merge, prompt); all five workers ran in smoke mode |
| 2026-09-27 | 2.5.8: R6-6 added (clamp factor by orbit branch; 28 tasks, about 15 core-h); bundle rebuilt with library 2.5.8 (916 tasks) |
| 2026-09-27 | 2.5.9: R6-7 added (c with the peak-envelope end measure; 22 tasks, about 70 core-h); bundle rebuilt with library 2.5.9 (938 tasks) |
| 2026-09-27 | 2.5.10: library changes outside the workers (dense orbit model, detection uncertainty); the bundle (2.5.9) needs no rebuild, and 2.5.10 satisfies its version check |
| 2026-09-27 | 2.5.10 bundle: library 2.5.10; tasks split into runtime classes (short/medium/long, 938 tasks, about 775 core-h estimated); resumable workers; submit and merge scripts; standalone Claude Code prompt with calibration and triage |
| 2026-09-27 | 2.5.11 (documents v2.80): no code changes; the bundle (2.5.10) stays as it is |
