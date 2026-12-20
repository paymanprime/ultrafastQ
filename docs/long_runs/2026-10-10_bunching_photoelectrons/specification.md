# Cluster round 8: long runs for Pillar C (library 2.12.9; returned 2026-10-10)

Status: **returned 2026-10-10 and integrated in release 2.16.0.** Princeton Della, 371 runs of R8-1 to R8-6 (79 of R8-3b's
90 before the user cancelled the rest in favour of round 9), 967 core-h; the operator's report, merge, raw extracts and
R8-1's plan (`r8_1_points.json`) are in `docs/data/round8`. Release 2.16.0 re-analyses every family where the merge's measure or design was wrong
(`docs/round8_analysis.py` → `docs/data/round8/round8_derived.json`, packaged as `benchmarks/data/cluster_round8.json`),
adds the record `cluster_round8` (20 checks, 7 documented failures), and fixes what the round exposed in the library.
What still needs a run is in `docs/cluster_round10.md` (the final round).

The round ran from the bundle of library 2.12.9 (`ultrafastq_v2_141.zip`) under NumPy 2.4.6 (2.5.3 broke its FE-DVR
grid, fixed in 2.13.3). Its stage C (R8-3b) could not be built by its task builder (the `ShotSet` of
`sample_intensities` read as a dict); the operator repaired the builder in place and ran it. R8-7 to R8-13 run in round 9.

## Results (returned 2026-10-10)

**What the round exposed in the library (fixed in 2.16.0).**
- **The SFA's time step aliases photoelectron spectra.** `semiclassical.sfa_photoelectron_amplitudes` chose its time
  step from the phase curvature only. Above the energy where the integrand's largest local frequency,
  (sqrt(2 E) + A_max)² / 2 + Ip, reaches 2π/dt, the spectrum carries images of the plateau at about n 2π/dt, at up to the
  plateau's own level (direct and rescattered amplitudes alike). They move with dt and vanish when it is refined (a
  hydrogen shot at 2.8 I_sat: at 450 points per cycle the rescattered density stays at 10⁻¹⁰ beyond 24 Up(I_sat); at
  900 and 1800 it falls to 10⁻²⁴ and 10⁻²⁸). All 16 hydrogen single shots of R8-3a and 10 of 16 argon ones reach past
  their alias onset. The function now reports the onset (`alias_onset_energy`), warns beyond the alias-free energy
  (`SFAAliasWarning`, `alias["ok"]`) and gives the number of points that is free of images (`alias_free_points`);
  `strong_field.electron_clamp.sfa_rescattered_envelope` uses it. The local SFA clamp factor of release 2.9.3
  (`docs/c3_sfa_clamp.py`) was computed with aliased steps; recomputed alias-free, its single-shot ends still did not
  rise with the intensity (below).
- **The SFA's rescattering core and the electron clamp.** With the Yukawa core, the soft forward rescattering of a
  strong shot rises up to four decades above its plateau at low energies, and the scale-free end of the single shot
  stops there: alias-free, the hydrogen shots of the local clamp end at 1.2–5.5 a.u. from 0.5 to 2.8 I_sat, and c_e
  stays undetermined. `core="zero_range"` (the Yukawa core's short-range limit, the model of the backscattered plateau
  of Becker, Lohr and Kleber) removes the rise: the rescattered density is a plateau from low energies to its end, as in
  the orbit model, and the inner integral no longer depends on the final momentum, so a shot costs as much as its direct
  amplitude. The SFA's plateau keeps interference minima, so each end is taken on the spectrum's falling envelope, which
  leaves the orbit model's spectra unchanged (`strong_field.electron_clamp.falling_envelope`; the comb average no longer
  lifts the last points of a grid). With these definitions the four-mode clamp of release 2.9.3 is determined: c_e =
  1.74 and 2.31 at x = 0.35 and 0.5, against 1.64 and 2.16 for the orbit model on the same nodes and single shots (level
  +6.5 %).
- **The SFA's rescattering core.** `core=` also takes the Tong–Lin potential of the 3D TDSE (`tong_lin_form_factor`).
- **Checkpoints of the FE-DVR solver.** `TDSE3DFEDVR.run(stop_after=, resume=)`, as the uniform solver, through the pulse
  and the field-free continuation; `tdse3d.checkpoint.save_checkpoint`/`load_checkpoint` write and read them atomically.
  The strong R8-3b shots needed one to several days on one core and were lost to the wall-time limit with nothing kept.
- **Not a library defect: the tSURFF record.** The operator attributed the capped R8-3b ends to a Nyquist energy of the
  220 output samples per cycle (6.27 a.u.). The surface record is taken at every propagation step (2.12.9 as now), and
  tSURFF strides it so that the fastest phase advances at most 0.2 rad per used step; no such limit applies. The ends
  were capped by the energy grids (below).

**R8-1 (the 3D part of the C1 flagship).** On the same 16 driver samples (2.125 × 10¹⁴ W/cm²), the 3D g2 is 12.2, 10.2
and 7.8 at H3–H7 and 3.1–6.3 at H9–H25; the 1D TDSE gives 3.8–9.7 and the SFA with depletion 2.3–7.0. The plan's
tolerance for the IC checks was not set before the results returned; set now from the local SFA–1D comparison at one
absolute intensity (the largest |Δ log10 g2| over H3–H25, 0.62) it is post hoc. The 1D TDSE lies within it at every order
(at most 0.33); the SFA at H5–H25 but not at H3 (−0.73, a below-threshold order). The squeezing coefficient is positive at
every order in all three models. **The flagship's answer:** in 3D, depletion clamps the bunching the high orders inherit
(g2 ≤ 6.3 at H9–H25, against ≥ 22.7 for the undepleted SFA). The amplitudes were read from 120 output samples per cycle
(Nyquist H60); round 9's R9-7 measures the effect, and round 10 (R10-1) reruns the 3D part at the headroom with the
tolerance stated before the runs.

**R8-2 (argon photoelectrons in 3D).** The length-gauge yields are 0.017, 0.082 and 0.271 at 0.35, 0.5 and 0.7 × 4.25 ×
10¹⁴ W/cm². The velocity gauge at the grid's step gives 16.4 and at half the step 0.030: round 4's artefact also sets the
photoelectrons. The merge's scale-free end found the direct electrons' edge (3.0–3.4 Up); with C3.1's break-point measure
along the polarization the plateau ends at 10.62, 11.20 and 8.35 Up against the cutoff law's 10.96, 10.68 and 10.48 Up
(−3.2, +4.9, −20 %; cones of 13–28 degrees agree). At 0.7 the plateau rises by half a decade at 6.5–8 Up and the grid ends
at 12 Up, below C3.1's window (1.4 times the classical end); round 10 extends the grid to 16 Up, adds 0.6 and 0.8, and
tests the partial waves. The SFA of the same pulses ends at 9.90, 10.11 and 10.21 Up. **The plateau's height:** relative
to the direct electrons, the 3D plateau at 4–8 Up is 100–300 times the first-Born SFA's with a Yukawa core of unit charge,
and 4–11 times with the 3D TDSE's own Tong–Lin potential (`core=`): the first-Born amplitude does not carry argon's
backscattering strength. The merge's split at 2 Up measured the direct electrons' tail, not the plateau.

**R8-3 (the electron clamp).** The round did not determine c_e in either model, for reasons of design, not of physics:
- R8-3a (SFA): the ensemble shots' energies end at 14 Up of the mean (hydrogen 4.92 and 7.04 a.u., argon 3.41 and 4.87 a.u.
  at x = 0.35 and 0.5), below the 10 Up ends of 11 of 24 shots per ensemble (32 % of the weight); the single shots run to
  14 Up of I_sat with 200–500 points per cycle, past their alias onsets (above), so their ends do not rise with the
  intensity; and the merge mixed x = 0.35 and 0.5.
- R8-3b (3D, 53 shots): the ensemble grids end at 14 Up of the mean (4.57 and 5.14 a.u.), below the 10 Up ends of 11–12
  shots; the strong single shots were cancelled.
- The orbit model puts the ensemble ends of single-mode BSV at 40–60 Up of I_sat (hydrogen) and the single-shot ends at
  up to 80 Up(I_sat) at 11 I_sat. Release 2.16.0 computes the SFA part at the registered configurations on such grids,
  alias-free and with the zero-range core: levels of 4.96 for hydrogen (exact rates) and 4.29 for argon (ppt_p), 6.1 and
  28 % below the orbit model on the same nodes and single shots (5.28 and 5.98) and below the predictions 5.47 and 5.89.
  Beyond a few I_sat, where these ensembles end, the SFA's single-shot ends jump between a main plateau and its
  shoulders (argon: 26.3, 21.2 and 22.9 a.u. at 4.7, 5.1 and 5.6 I_sat), so c_e is taken through 15 more single shots
  from 2 I_sat up (the 13 registered shots alone give 4.94 and 4.29). Both predictions score consistent within the
  systematic ranges (record `predictions`: the definition range of the end), and the SFA–orbit difference exceeds the
  model term of 6 %, far for argon (`photoelectrons/sfa_electron_clamp_against_the_orbit_model`, documented). The 3D
  ensemble is beyond the partial waves the 3D runs can converge there; round 10 tests the orbit model's single-shot
  growth in 3D instead (R10-3b).

**R8-4 (the solid clamp of ZnO, zone-averaged).** Breakdown at n_c: 0.2908 V/Å along Γ–M (the local estimate 0.291),
0.3393 along Γ–A; at 3 n_c 0.3604 and 0.4372, at 10 n_c 0.4647 and 0.4991. **The share of the above-gap interband yield
beyond breakdown** (single-mode BSV, 0.2 I_bd, Γ–M) is 0.748 over H9–H20 (0.758 with the field grid refined near
breakdown) against 0.756 on the k⊥ = 0 line: the zone average keeps it. The merge's 0.322 used the total spectra, whose
intraband part comes from the shots below breakdown. At the same mean intensity, breakdown at 3 n_c gives 0.43 and at 10
n_c 0.11 (the definition range); four modes give 0.062. The quadrature flags were pessimistic (54 against 102 nodes): from
102 to 774 nodes the 48 shares move by at most 0.002; the field grid moves them by up to 0.03 (Γ–A). **The interband
ceiling:** along Γ–A the interband end stays at H17.4–H19.2 from 0.15 to 0.45 V/Å (maximum-gap order 15.7), a ceiling of
the band structure; along Γ–M it reaches the maximum-gap order H31 only at 0.39 V/Å, beyond breakdown at n_c and 3 n_c.
The merge's "ceiling order" 1 was the argmax over all orders. The share is registered as a C4 prediction (release 2.16.0,
`docs/c4_register_predictions.py`); the ceiling is recorded as a check. **Ghimire et al. (2011) with the zone average:**
at 0.589 V/Å, the field of the grid nearest 0.6 V/Å, the full spectrum along Γ–M falls by 0.7 decades from H21 to H40
and does not end within the 40 orders computed, so the zone average does not change the failed comparison of the single
line (criterion H21–H29; a recorded failure of the record `cluster_round8`).

**R8-5 (tilted H2+).** The aligned minimum is reproduced (1.291 a.u. at 0 degrees; the local runs give 1.29–1.35). The
merge's minimum finder (0.05 a.u. of smoothing) followed the interference fringes of the gated burst (about 2ω apart).
Smoothed over them (0.12–0.2 a.u.), the minimum lies at 1.33 ± 0.01 a.u. at every angle from 0 to 60 degrees, where k R
cos(θ) = π moves from 1.23 to 2.10 a.u. inside the plateau (0–40 degrees; the cutoff is 2.43 a.u.). At 80 degrees the
m_max partner moves the tracked feature by 0.11 a.u., but the bracket lies at 41 a.u. there. Whether the gate or the tilted
dynamics holds the minimum in place is open; round 10 (R10-5) uses full 8-cycle pulses, in which the aligned minimum lies
at H19–H21 (local run, the bracket H21).

**R8-6 (aligned H2+ with a weak 2ω field).** The reference check stated before the runs failed: the eps = 0 run's even
harmonics are up to 1.3 × 10⁻² of the odd neighbours at H30 on the exact harmonic frequencies of the flat top (the merge's
measure, a window maximum and a denominator at the two-centre minimum near H23, gave up to 8 × 10⁻²). The floor is common
to all runs: the phase-independent part of the 2ω-induced difference is below 2 × 10⁻⁵ of it. The 2ω-induced H30 ratio is
9.9 × 10⁻³ (8.5–10.1 × 10⁻³ over three windows; 3 × 10⁻³ to 1.7 × 10⁻² over the phases), about four times the registered
2.49 × 10⁻³, but by the rule stated before the runs these scores are not used. Round 10 (R10-6) scores prediction 877f0f4a
with the measure stated in `docs/cluster_round10.md`.

**The operator's open issues**, answered: (1) R8-6's check measure, above; (2) R8-5 at 80 degrees, above; (3) R8-4's
quadrature flags, above; (4) R8-4's ceiling order, above; (5) the cancelled R8-3b runs: superseded by round 10's R10-3b,
not by round 9, whose R8-3b repeats the 14 Up grids; (6) R8-3a's inversion, above; (7) R8-2's plateau end, above; (8) the
velocity gauge, above; (9) the stage-C builder: fixed in round 9's bundle; (10) checkpoints of the 3D workers: the FE-DVR
solver has them in 2.16.0, and round 10's long tasks use them.

## The plan as bundled

This list collects the long runs that the Pillar C steps (`docs/pillarC_implementation_plan.md`) need. Each entry is written when the code that runs it lands, so that the task, its cost and what it decides are known exactly. The bundle (workers, task lists, SLURM scripts, merge, operator prompt) is built at the end, as for round 7.

**Conventions.**
- Every task names the library function and the arguments it calls, the outputs it stores, and what the result decides.
- Cost estimates are scaled from local timings and marked as such.
- Tasks whose inputs depend on rounds 6 or 7 say so. They are submitted only after those results are merged.
- Model atoms run in the length gauge, or in the velocity gauge only with a time-step convergence check. This is the round-4 lesson (`docs/pillarB1_status.md`).

**Stages.** The dependencies split the round into three stages:
* **A, now:** R8-3 (SFA part), R8-4, R8-5, R8-6, R8-7, R8-8, R8-9, R8-10, R8-11, R8-12, R8-13. No dependencies; 802 tasks, about 525 scaled core-h (R8-7 alone about 400).
* **B, after round 7 is merged (done 2026-10-09):** R8-1 and R8-2. They need `summary_round7.json`: argon's `["r7_11"]["Ar"]["I_sat_3d"]` and hydrogen's `["r7_10"]["saturation"]["I_sat_native"]`.
* **C, after R8-2 is merged:** R8-3 (3D part), with single 3D shots for the inversion. Round 8's bundle cannot build it; it runs in round 9 as R8-3b.

## Tasks

| Id | Step | Task | Depends on | Cost (core-h) | Status |
|---|---|---|---|---|---|
| R8-1 | C1.5 | 3D part of the C1 flagship: the harmonic state of BSV-driven argon (`TDSEAtom3D`, length gauge) at 0.5 I_sat | R7-10, R7-11 | ~40 (scaled) | specified |
| R8-2 | C3.2 | strong-field argon photoelectrons in 3D (length gauge, FE-DVR, tSURFF) at 0.35, 0.5, 0.7 I_sat_3D; one velocity-gauge comparison | R7-10, R7-11 | ~8 (scaled) | specified |
| R8-3 | C3.3 | the electron clamp in the SFA and in 3D with angle-resolved backscattering (hydrogen, argon; single-mode BSV, x = 0.35 and 0.5) | R7-10, R7-11, R8-2 | ~60 (scaled) | SFA part (R8-3a) running in round 8; 3D part (R8-3b) bundled in round 9 (library 2.15.1) |
| R8-4 | C4.3–C4.4 | the solid clamp with the zone average in the spectra and the breakdown definition range (ZnO along Γ–M and Γ–A; BSV with 1 and 4 modes) | — | ~20 (scaled) | specified |
| R8-5 | C5.1 | tilted H2+: the alignment scan of the two-centre minimum with coupled m (single-trajectory gate) | — | ~40–80 (scaled) | specified (code in 2.12.0) |
| R8-6 | C5.4 | long-pulse 3D runs of aligned H2+ with a weak phase-random 2ω field: scores prediction 877f0f4a | — | ~2 (scaled) | specified (code in 2.12.0) |
| R8-7 | D-6 | the node certificate of the 3D clamp: hydrogen, single-mode BSV at 0.35 and 0.5 I_sat; four replicas of 64 importance-sampled shots (round 4 used 32) | — | ~400 (scaled) | bundled in round 9 (library 2.15.1; specified (code in 2.13.5)) |
| R8-8 | D-6 | node certificates of the SFA clamp scans: the 12 points of `m8_nodes_scan.py` at 96, 192, 384 nodes | — | ~2–4 (scaled) | bundled in round 9 (library 2.15.1; specified (code in 2.13.5)) |
| R8-9 | D-7 | the Qprop references rerun with their commands and input decks stored: the 3D hydrogen comparison rows at 1.0–2.5×10¹⁴ W/cm², the ATI run at 10¹⁴ W/cm², the 1s energies at dr 0.2, 0.15, 0.1 | — | ~2 (scaled) | bundled in round 9 (library 2.15.1; specified (references in 2.13.7)) |
| R8-10 | E-3 | the containers on the cluster: the Apptainer image of the release (`apptainer/ultrafastq.def`) and Qprop's (`apptainer/qprop.def`), with the fast tests in the first and one stored Qprop reference (the 1s energy at dr 0.2) in the second | — | ~1 (scaled) | bundled in round 9 (library 2.15.1; specified (definitions in 2.14.2)) |
| R8-11 | E-4 | level 2 of the reproduction on one node: the 30 rules of level 2 rerun in a copy of the checkout, their outputs compared with the stored ones, the papers rebuilt on them; the measured time of every rule | — | ~8 (scaled) | bundled in round 9 (library 2.15.1; specified (2.14.3)) |
| R8-12 | E-5 | the workflows on Della with `profiles/della`: the clamp scan of the 16- and 32-cycle points and a trajectory-level run, each accepted against its stored result | — | ~3 (scaled) | bundled in round 9 (library 2.15.1; specified (2.14.4)) |
| R8-13 | E-7 | the batched kernels on one 32-core node: the tracked kernels at 1 to 32 threads | — | ~1 (scaled) | bundled in round 9 (library 2.15.1; specified (2.14.6)) |
| — | — | (further entries are added as the Pillar C, D and E steps land) | — | — | — |

## R8-1: the 3D part of the C1 flagship (step C1.5)

**What it computes.** The harmonic state of argon driven by single-mode bright squeezed vacuum, with the native 3D TDSE as the single-emitter response, on the same Wigner samples as the local SFA and 1D runs (`docs/c1_flagship.py`).
* **Call:** `HarmonicState.from_scenario(sc, orders=(3, 5, ..., 25), coupling=1.0, n=16, method="stratified", rng=default_rng(0), decomposition="W", pts_per_cycle=120, spec=DerivativeSpec(levels=1))`.
* **Scenario:** `Scenario(DriverSpec("bsv", 0.5 * I_sat_3D, omega_au=0.057, n_cycles=8.0), TargetSpec("atom", "Ar", "tdse3d"), conditions={"photons_per_pulse": 1e12})`.
* **Model:** length gauge (the round-4 lesson), with the grid of the R7-11 argon runs.
* **Work units:** 16 samples times 5 response evaluations is 80 single-pulse runs. A dry run of the mixture builder records every requested driver amplitude (`make_tasks_round8.py`, stage B), and each of 16 tasks evaluates its rows. The merge replays the builder with a lookup that verifies every requested row; locally, the split state equals the direct computation exactly.
* **The same rows for SFA and 1D (bundle).** The local runs used n = 64 samples, not the same samples as n = 16. So the SFA (with depletion) and 1D-TDSE responses are evaluated on the identical rows on the cluster, which is cheap, and the IC comparisons are of responses on the same driver samples at the same absolute intensity.

**Outputs, per order:** the complex amplitudes of every evaluation (so the state can be rebuilt with any coupling); g2 with a bootstrap interval over components; the squeezing coefficient lambda_min(K).

**What it decides.**
* **IC checks of direction C1 (targets: 3).** With the same samples, the per-order g2 and squeezing coefficient are compared between SFA, 1D and 3D, as two checks: SFA against 3D, and 1D against 3D. The tolerance is set from the local SFA-1D comparison and the bootstrap spread before the results return.
* **The flagship's answer.** Whether the 3D depletion ceiling limits the statistics transferred to the high orders as the SFA with depletion does.

**Depends on.**
* R7-11 (not R7-10, which compares hydrogen with Qprop): the 3D argon saturation intensity, `summary_round7["r7_11"]["Ar"]["I_sat_3d"]`, which sets 0.5 I_sat_3D. Round 4's provisional value is 4.10e14 W/cm^2.
* R7-11: the length-gauge argon depletion check (about 0.006 near 1e14, not the 0.07 of the velocity-gauge artefact).

**Cost.** About 40 core-h. It is scaled from R7-11, where one 8-cycle argon pulse in 3D took about 0.5 core-h (72 tasks, 36 core-h), and is to be recalibrated in round 8's calibration stage.

## R8-2: strong-field argon photoelectrons in 3D (step C3.2)

**What it computes.** The angle-resolved photoelectron spectrum of argon at 800 nm in 3D.
* **Solver:** `TDSE3DFEDVR` with the Tong-Lin core, which resolves the 3p level (-0.5797 against Ip 0.5792; a uniform grid with dr = 0.1 gives -0.696). Length gauge.
* **Field:** 8 cycles sin^2 at 0.35, 0.5 and 0.7 I_sat_3D.
* **Run:** with a surface at R = 60 a.u. inside an element and 600 a.u. of field-free propagation, so that electrons up to about 10 Up pass R.
* **Spectrum:** `tsurff_spectrum` with the length-gauge Volkov waves on energies 0.01-12 Up and 24 angles; the 1D-to-3D partial-wave count follows the R7-11 grid.
* **One comparison run** at 0.5 I_sat in the velocity gauge (uniform grid, dt and dt/2), which tests the round-4 artefact on photoelectrons.

**Outputs.** dP/dE dOmega with the surface records (to recompute on other grids), yields, depletion.

**What it decides.**
* **IC checks of direction C3 (targets: 2):**
  * the rescattering plateau end against the SFA of C3.1 (`semiclassical.sfa_photoelectrons`) and the cutoff law 10.007 Up + 0.538 Ip;
  * the ratio of rescattered to direct yield against the SFA with a Yukawa core.
* **The velocity-gauge question:** whether the round-4 artefact shows on photoelectrons.
* **The input of C3.3:** the electron clamp needs these spectra under BSV in 3D.

**Depends on.** R7-10 (I_sat_3D of argon) and R7-11 (the length-gauge argon grid).

**Cost.** About 8 core-h: 4 runs of about 1 core-h (the R7-11 argon pulse, 0.5 core-h, plus the field-free continuation) and the velocity-gauge pair. Scaled, to be recalibrated in round 8's calibration stage.

## R8-3: the electron clamp with angle-resolved backscattering (step C3.3)

**Why.** Along the polarization axis, an ensemble of depleted SFA shots has no measurable backscattering end: the direct and soft-rescattered electrons of the strong shots fall where the weaker shots' plateaus end (`strong_field.electron_clamp`; CHANGELOG 2.9.3). Backscattered electrons are separated by angle: at the plateau's high energies they dominate the emission near the polarization axis, while direct electrons stop near 2 Up and soft rescattering stays at small momentum transfer. The ensemble end is therefore measured on the angle-resolved spectrum, and c_e follows from the same inversion through single shots.

**What it computes.**
* **SFA** (`semiclassical.sfa_photoelectron_amplitudes` with `rate_model`): per shot of the Gamma-law quadrature, the angle-resolved density on energies to 14 Up and 24 angles, with the time step from the curvature criterion. Hydrogen (exact rates + PPT) and argon (p-shell PPT), 800 nm, 8 cycles, single-mode BSV, x = 0.35 and 0.5. About 40 shots and 12 single-shot intensities per case.
* **3D:** the same for x = 0.35 with `TDSE3DFEDVR` in the length gauge and tSURFF (R8-2's setup), about 24 importance-sampled shots per target. The inversion uses 6 single 3D shots per target at 0.2–8 I_sat; argon runs m = 0 and 1 of the closed p shell.

**Outputs.** The densities (to recompute any end measure), the ensemble and single-shot ends under the scale-free and fixed-reference measures, and c_e with its bootstrap interval.

**What it decides.**
* The SFA and 3D values of c_e, against the orbit model's registered predictions (H 5.47, Ar 5.89; definition range down to 3.32, 3.75). These are the first scores of the C3 predictions.
* Whether the partial clamp holds beyond the orbit model.

**Depends on.** R7-10 and R7-11 (I_sat and the grid of 3D argon), R8-2 (the 3D photoelectron setup).

**Round 9.** The 3D part runs in round 9 as R8-3b (`docs/cluster_round9.md`): round 8's stage-C builder cannot make its task lines.

**Cost.** About 60 core-h: the SFA part about 10 core-h (shots up to about 8 x <I> need up to about 500 points per cycle and 3000 energies), the 3D part about 50 core-h (48 pulses of about 1 core-h). Scaled, to be recalibrated.

## R8-4: the solid clamp with the zone average and the breakdown definition range (steps C4.3–C4.4)

**Why.** Locally (`solids.clamp`, CHANGELOG 2.9.9) the breakdown criterion uses the zone-averaged, dephasing-free carrier density, but the spectra of the BSV ensembles use the k_perp = 0 line. That line overstates the excitation about tenfold, and the 1-fs dephasing a further 6 to 10^4-fold. Two more inputs are open:
* the share of the above-gap yield carried by shots beyond breakdown, 75–93 % over H11–H31 (83 % at H21) for single-mode BSV at a fifth of the breakdown intensity on one line through the zone (`reference/c4_saturation/zno_solid_clamp.json`, regenerated with the quadrature split at breakdown of library 2.12.8; the earlier grid gave 76–87 %), must hold with zone-averaged spectra;
* the breakdown criterion needs a definition range before the C4 predictions are registered.

**What it computes.**
* ZnO along Γ–M and Γ–A (Table I), 3.25 µm, 8-cycle sin² pulses.
* Spectra from 25 transverse lines (gap offsets with the k·p dipole recomputed), with the material's T2.
* The breakdown field at the critical density n_c and at 3 n_c and 10 n_c.
* BSV ensembles at x = 0.05, 0.1, 0.2 and 0.5 of each breakdown intensity, for 1 and 4 modes, by the merge: the shots placed with a quadrature split at breakdown (`ensembles.estimators.threshold_split_nodes`, library 2.12.8; 102 nodes, tail to 1e-6), each share certified against 54 nodes (`quadrature_change` in the summary). A grid that ignores the threshold converges slowly and not monotonically for this share (0.758, 0.721, 0.765 at 24, 48, 96 nodes).

**Outputs.** Per ensemble: the spectra, the ends, and the per-order shares from beyond-breakdown shots.

**What it decides.** The two registered C4 predictions:
* the share of the above-gap interband yield from beyond-breakdown shots at a stated mean intensity;
* the interband ceiling at the maximum-gap order.

Each comes with the definition range of the breakdown criterion.

**Design (bundle).** A shot's spectrum depends only on its peak field. So the zone-averaged spectra (25 transverse lines from `solids.saturation.kp_transverse_lines`) are computed once per direction on a common grid of 40 peak fields from 0.01 to 2 V/Å. The breakdown field at n_c, 3 n_c and 10 n_c is a bisection over `population_estimate`. The merge builds every ensemble (criterion, x, M) by interpolating in the field grid.

**Cost.** About 26 core-h: 2 directions × 40 fields × 25 lines × about 40 s, plus the 6 breakdown bisections. An earlier line multiplied ensembles and shots directly (2 × 3 × 8 × 24 × 25 × 40 s); that is about 320 core-h, not the 20 it stated. Scaled, to be recalibrated.

## R8-5: the alignment scan of the two-centre minimum of H2+ (step C5.1)

**Why.** Locally (`tdse3d.molecular`, CHANGELOG 2.11.4) the molecule lies along the field, so m is conserved. With a single short trajectory, the two-centre minimum of aligned H2+ sits at 1.29–1.35 a.u., near the Ip-corrected end of the bracket of kR = π. Van der Zwan and Lein (arXiv:1006.1824, 2D) follow the minimum over the alignment angle, and their trend is the published test. A tilted molecule couples m through the rotated multipoles. The angular basis grows from about 51 to about 961 functions (m up to ±10 at l_max = 50), which is out of reach locally.

**Code (library 2.12.0).** `tdse3d.molecular_tilted.tilted_molecule_run`. The molecule stays along z, so its multipoles stay m-diagonal, and the field is tilted. Its x part couples m to m ± 1 through an exactly exponentiated dipole step. Rotational invariance is exact for an atom (1e-13).

**What it computes.**
* H2+ at R = 2 bohr, 780 nm, 2e14 W/cm², the single-trajectory gate (a constant-amplitude sine, dipole gated at 0.95 T after the adiabatic polarization is removed).
* Alignment angles 0°–80° in steps of 10°, with the same-Ip one-centre reference.
* Both polarization components of the emitted dipole.

**Outputs.** Per angle: the spectra of both components, the position and depth of the minimum, and the polarization angle and ellipticity near it.

**What it decides.** Whether the minimum follows R cos θ = π/k, with k moving from the Ip-corrected relation at low harmonics towards the SFA relation at high harmonics, as van der Zwan and Lein find. This is an MP check of the alignment dependence that the aligned case cannot provide.

**Cost.** About 40–80 core-h. The aligned gated run took 43 s with 51 partial waves; the anisotropic step scales as the square of the angular basis, (961/51)² ≈ 355 times, which gives about 4 h per angle and 9 angles. Scaled, to be recalibrated once the code lands.

## R8-6: long-pulse runs of aligned H2+ with a weak phase-random 2ω field (step C5.4)

**Why.** The registered prediction 877f0f4a gives the even-to-odd intensity ratio of H30 of aligned H2+ under a thermal 2ω mode at 1e-4 of the driver: 2.49e-3, from single half-cycle responses. The five-cycle pulses available locally do not resolve the harmonics, because the envelope fills the even orders. A long pulse tests the half-cycle formulation directly.

**Code (library 2.12.0).** `molecular_tdse_run(stop_after=, resume=)`, with the carried anisotropic half step in the checkpoint (identical to the uninterrupted run to 6e-16), and `tdse3d.pulses.TwoColourPulse`.

**What it computes.**
* H2+ at R = 2 bohr, 780 nm, 2e14 W/cm², a 20-cycle flat-top pulse (2-cycle ramps).
* The 2ω field at 1 % of the fundamental and 8 relative phases, plus one run without it.
* The grid of the local runs: l_max = 50, dr = 0.05, r_abs = 45, dt = 0.025.

**Outputs.** Per phase: the dipole, and the odd and even harmonic intensities from H10 to H40.

**What it decides.** The prediction 877f0f4a. The phase-averaged even intensity over the odd one at ε = 0.01 is the thermal ratio at ρ = 1e-4.

**Cost.** About 2 core-h: 9 runs of about 12 min each (scaled from 150 s for five cycles).

## R8-7: the node certificate of the 3D clamp (Pillar D, D-6)

**Why.** The certificate audit (`docs/certificate_audit.md`) finds the 3D clamp level of hydrogen not converged in the node number. The level is the mean of the −25 dB ends at 0.35 and 0.5 I_sat. It moves 3.9, 2.4 and 2.8 orders over 16, 24, 32 and 48 stratified nodes (round 3), against the one order the policy allows for driver ensembles. The check `tdse3d_hydrogen/the_3d_level_is_node_stable` is therefore reported as unconverged, and c (1.26–1.30 over 24–48 nodes) is quoted as a band. Round 4 ran importance-sampled sets of 32 shots. Its replicas spread by 7.1 and 8.6 orders at 0.5 and 0.7 I_sat, short of its own acceptance of one order, and its two replicas at 0.35 I_sat have identical ends, so they were not independent samples (found in D-7; the round-4 checks are unconverged by their replica certificates). Its rule for that case, doubling n, was not run.

**Code (library 2.13.5).** `media.TDSEAtom3D` (native solver, length gauge, `grid="auto"`, the round-4 settings above 1.5×10¹⁵ W/cm²), with a run store, so that every shot keeps its certificates. The shots come from `ensembles.estimators.sample_intensities(GammaIntensityLaw(mean, 1), 64, "importance", kappa=2.5)`, the round-4 construction with n doubled.

**What it computes.**
* Hydrogen, 800 nm, eight-cycle sin² pulses, single-mode BSV at the two means of the level, 0.35 and 0.5 I_sat (1.675 and 2.393×10¹⁴ W/cm², as in round 4).
* Four independent replicas of 64 importance-sampled shots per mean (seeds 1–4). The merge rejects replicas whose ends are identical: they would not be independent (`certificate_policy.replica_certificate`).
* One task per shot: 512 shots.

**Outputs.** Per shot: the harmonic amplitudes, the ionization and the depletion. The merge forms per replica and mean:
* the weighted ensemble spectrum and its −25 dB end;
* the level and c;
* the replica spread of the level and its certificate against the round-4 sets of 32 shots.

**What it decides.** Whether the 3D level converges to one order. If the replica spread of the level falls below one order, the check passes as converged and the 3D clamp is certified. If not, the level and c stay as bands, with the Monte Carlo error now measured.

**Cost.** About 400 core-h, scaled from round 4, where 192 shots at these means took 150 core-h with Qprop. To be recalibrated on the first tasks of the native solver.

## R8-8: node certificates of the SFA clamp scans (Pillar D, D-6)

**Why.** The audit finds the SFA clamp scans not converged in the node number. Between the stored 12 and 48 nodes their ends move by 2.7–22.5 orders over the 12 points, with a median of 9.2. The papers report this spread as the node uncertainty of the clamp levels. One point was taken to convergence by the round-2 node study (ADK, 2×10¹⁴ W/cm²): the ends stabilize at H73.7 from 96 nodes, and 48 nodes lie 2.1 orders below it.

**Code (library 2.13.5).** `docs/data/m8_nodes_scan.py`: `run_experiment(BSVDriver(1), GasJet(Ip=0.5, depletion=True, rate_model=m), E0, 0.057, n_samples=n, mode="intensity", pts_per_cycle=440)` and `spectrum_cutoff` over the plateau H11 to N_c.

**What it computes.**
* The 12 points of the scan: ADK and exact rates with PPT, at the means 0.5, 0.75, 1.0, 1.5, 2.0 and 2.5×10¹⁴ W/cm².
* At each point, 96, 192 and 384 CDF-stratified nodes.
* 36 tasks.

**Outputs.** Per task, the −20, −25 and −30 dB ends of the ensemble spectrum.

**What it decides.**
* The node certificate of each point: whether its end moves by less than one order between 192 and 384 nodes.
* The error of the 12- and 48-node ends behind the reported clamp levels.

**Cost.** About 2–4 core-h. The 12-node runs take about 20 s locally (1.8 s per node).

## R8-9: the Qprop references with their commands and input decks (Pillar D, D-7)

**Why.** The IC checks against Qprop read stored outputs of cluster rounds 1–4 (`benchmarks/data/external/references.json`). Their files are hashed and their numerical parameters recorded, but the exact command lines of the runs were not stored with them. A reference that cannot be rerun from a recorded command is weaker than one that can.

**Code.** The Qprop backend of `docs/cluster/qprop/adapter.py` (`run_single("qprop", I_wcm2, outdir, cfg)`, grids from `qprop_grid`) with the programs in `docs/cluster/qprop/uq`; the i-SURFV programs in `docs/cluster/qprop/ati`; `imag_prop` alone for the energies.

**What it computes.**
* The 3D hydrogen comparison rows at 1.0, 1.5, 2.0 and 2.5×10¹⁴ W/cm² (eight-cycle sin² pulse, 800 nm): the −25 dB end, the ground-state depletion and the ionization inside 20 a.u.
* The photoelectron spectrum at 10¹⁴ W/cm² (i-SURFV, the settings of `docs/data/tdse3d/ati_meta.json`) and its ATI peak spacing.
* The 1s energy by imaginary-time propagation at dr 0.2, 0.15 and 0.1.
* 8 tasks. Each stores its command line, its input deck, the Qprop build hash and its wall time with the outputs.

**Outputs.** The rows in the format of `benchmarks/data/tdse3d_hydrogen.json` (`comparison`, `ati_1e14`) and of `benchmarks/data/external/qprop_1s_energies.json`, with the commands.

**What it decides.** Whether the stored references reproduce from recorded commands. Within the checks' tolerances, the references gain their commands, and `references.json` is regenerated with the new hashes. Beyond them, the difference is a finding, reported with the IC checks that read the reference.

**Cost.** About 2 core-h. The round-1 ATI run took 0.3 h; a comparison row at these intensities takes about 10 min.

## R8-10: the containers on the cluster (Pillar E, E-3)

**Why.** The library's images cannot be built in its development environment, which reaches no container registry, and the hosted runners that build the CPU and TeX images have no Apptainer and no Qprop tarball. Della runs Apptainer, not Docker, and holds the Qprop tarball of rounds 1–4.

**Code.** `apptainer/ultrafastq.def` (the CPU image of the release, from GHCR; `--build-arg VERSION=<release>`) and `apptainer/qprop.def` (Qprop 3.2 from `docker/qprop/qprop_v3.2.tar.gz`, whose SHA-256 the build checks, with the drivers of `docs/cluster/qprop`).

**What it computes.**
* `apptainer build ultrafastq.sif apptainer/ultrafastq.def`, then `apptainer run ultrafastq.sif version` and the fast tests from a checkout of the release inside the image (`apptainer exec ultrafastq.sif python -m pytest -q`).
* `apptainer build qprop.sif apptainer/qprop.def`, then the 1s energy of hydrogen by imaginary-time propagation at dr 0.2 inside it (`imag_prop` of the uq driver, the grid of R8-9).
* 2 tasks; each stores the image digest, the build log and the wall time.

**Outputs.** The two images' digests and logs, the test summary, and the 1s energy with its command line.

**What it decides.** Whether the images build and run on the cluster: the fast tests pass in the release image, and the 1s energy matches the stored reference (−0.500151 at dr 0.2, `benchmarks/data/external/qprop_1s_energies.json`) to its last digit. If they do, the next campaigns run in the images (Pillar E, E-5); if not, the difference is a finding about the definitions.

**Cost.** About 1 core-h, mostly the builds.

## R8-11: level 2 of the reproduction on one node (Pillar E, E-4)

**Why.** Level 2 recomputes every workstation-scale result of the papers from the library: 30 rules whose estimates sum to about 8 h on one core, the longest `fock_convergence` (about 90 min). The development environment has two cores and runs only the short rules; one node runs the level in about the time of its longest rule and measures every rule.

**Code.** From a checkout of release 2.14.3 or later (every input is in the repository; nothing is fetched):

```bash
python -m pip install -e ".[validation,viz,chemistry]" nbclient nbformat ipykernel
ultrafastq reproduce paper --level 2 --jobs 32 --outdir $SCRATCH/level2 --json level2.json --record
```

**What it computes.** In a copy of the checkout, every rule of level 2 of `reproduce.toml` (`validation_suite`, `certificates`, `a4_clamp_theory`, `m5e_detection`, `m5e_detection_uncertainty`, `pillarA_numbers`, `m1e_experiment_facing`, `m2e_source_statistics`, `m3e_cep`, `m4e_focusing`, `m3_ensemble_levels`, `m3_observability_certified`, `audit_observability`, `audit_certification_mc`, `fock_convergence`, `r1_universality`, `m8_nodes`, `ssh_scan`, `rasputnyi2024_orders`, `c1_flagship`, `c3_sfa_clamp`, `c3_tip_curves`, `c4_single_shot_scan`, `c4_solid_clamp`, `c4_ribbon_split`, `c5_h2plus_hhg`, `c5_pyscf_h2plus`, `c6_quantum_phase_matching`, `uqdata`, `flagship_notebooks`), each with its outputs removed and its steps traced; the outputs compared with the stored ones (JSON and NPZ within 1e-6 relative, times and versions excepted); the validation suite recomputed and compared check by check; the papers rebuilt on the recomputed results, whose printed numbers must not change. An interrupted run resumes from its directory.

**Outputs.** `level2.json` and `reproduction-report.json` (per rule: status, time, the outputs compared with their largest relative difference, the files read and written), the logs of the rules (`rules/*.log`), and `docs/data/reproduce_runs.json` with the recorded run.

**What it decides.** Whether the release's code reproduces the stored results of the papers. A rule that differs is either a change of the code since its result was stored (then the stored result is replaced in the next release, with the change in the evidence change log) or a computation that does not repeat (then its seeds or its tolerance are fixed). The measured times replace the estimates of the manifest and of the SM table of the reproduction levels.

**Cost.** About 8 core-h of work; one node of 32 cores for about 1.5 h (bounded by the longest rule).

## R8-12: the workflows on Della (Pillar E, E-5)

**Why.** The workflows of `workflows/` replace the hand-built bundles of rounds 2 and 3. They ran here with the local
profile; the Della profile (`profiles/della`: the account, 900 jobs at a time, short jobs grouped 60 to a SLURM job,
retries) has not met the scheduler.

**Code.** From a checkout of release 2.14.4 or later, with the account filled in `profiles/della/config.yaml`:

```bash
python -m pip install -e ".[workflows]"
snakemake -s workflows/clamp_scan/Snakefile --profile profiles/della --directory $SCRATCH/clamp \
    --config 'points=["H_800_16c_M1_adk","H_800_32c_M1_adk"]' accept_all
snakemake -s workflows/trajectory_scan/Snakefile --profile profiles/della --directory $SCRATCH/traj accept_all
ultrafastq workflow ingest clamp_scan --run $SCRATCH/clamp --report ingest_clamp.md
```

**What it computes.** The 16- and 32-cycle hydrogen points of the clamp scan (one job per grid intensity and per node,
grouped), and the trajectory-level run M4_adk_x0.35_n384_s0 of round 3; each accepted against its stored result, value
for value.

**Outputs.** The runs' directories (results, `.prov.json` of every job, Snakemake's logs), `ingest_clamp.md`, and the
SLURM accounting of the jobs (`sacct -j ...`): queue waits and run times per group.

**What it decides.** Whether the profile and the workflows run on the cluster as they do locally: the points are
accepted (they reproduce the stored ones exactly) and the grouping keeps the jobs out of the throttled queue. Then the
round-8 campaigns that remain run as workflows.

**Cost.** About 3 core-h (the trajectory run about 1.5 h of it).

## R8-13: the batched kernels on a cluster node (Pillar E, E-7)

**Why.** Release 2.14.6 runs the SFA shots of an ensemble as one batch whose threads take the shots in parallel, and
the 1D TDSE shots as the rows of one array. Here they ran on two cores. How the batch scales with the cores of a node
decides how the long clamp scans are cut into jobs: one job per ensemble with every core of a node, or one job per shot.

**Code.** From a checkout of release 2.14.6 or later, on one node with 32 cores:

```bash
for n in 1 2 4 8 16 32; do
    NUMBA_NUM_THREADS=$n ultrafastq perf run --json perf_threads_$n.json
done
```

**What it computes.** The tracked kernels of `ultrafastq.benchmarks.performance` at each thread count: the
24-shot SFA ensemble one shot after the other and batched, the ensemble layer, the 1D TDSE ensemble, the parallel map on
every core, and the Gaussian core.

**Outputs.** `perf_threads_*.json` (the times, the machine and the thread counts).

**What it decides.** The speed-up of the batch against the number of threads and the cores at which it saturates; with
it, whether the clamp scans of more than 100 cycles run one ensemble per node.

**Cost.** Under 1 core-h.
