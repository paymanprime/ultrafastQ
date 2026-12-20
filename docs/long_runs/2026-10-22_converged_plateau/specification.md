# Cluster round 10, supplement: what rounds 9 and 10 and Phase A left open (library 2.22.0; returned 2026-10-22)

Status: **returned 2026-10-22 and integrated in release 2.23.0.** Princeton Della, 291 tasks (none failed), 796.1
core-h (the arrays 707.5 against an estimate of about 1,290; S6's level 2 56.6, its workflows 1.5, S7's Qprop runs
21.1), from the bundle `cluster_bundle_round10_supp_v2.zip` of library 2.22.0, which the operator's environment check
confirmed. Round 10's directory had been deleted after its final delivery, so S1 propagated all five shots again (no
surface record was reused) and round 10's stage B (B3, B4), complete before the supplement started, was restored from the
delivered archive and merged. The report, the merge (and its version before S7's Qprop runs), the measured task costs
and the raw extracts are in `docs/data/round10_supp` (`docs/round10_supp_extract.py`, the deposit
`cluster-round10-supp-results`); the merge reproduces bit for bit from the returned outputs with this release's library.
Release 2.23.0 re-analyses each family where needed (`docs/round10_supp_analysis.py` →
`docs/data/round10_supp/round10_supp_derived.json`, packaged as `benchmarks/data/cluster_round10_supp.json`), adds the
records `cluster_round10_supp` and `cluster_phase_a` (S7 and S8 complete Phase A: `docs/cluster_phase_a.md`), fixes the
library issues S6 found, and re-scores the photoelectron plateau cells with S2's converged 3D runs.

## Results (returned 2026-10-22)

**S1 (hydrogen's depleted single-shot end in 3D).** At 2.8 I_sat (1.34 × 10¹⁵ W/cm², the ground state left at 3 × 10⁻⁴)
the axis spectrum, now to 100 a.u. (34 Up, 3.4 times the law's end), falls at most 1.84 decades below its 5–8 Up median
at l_max 200, 300 and 400, which agree to 0.003 decade: the shot has a floor, not an end, as round 9's fully depleted
argon shots; the 2.5-decade measure has no value there, and the growth of the end to 2.8 I_sat is undetermined
(`s1_2p8_isat_end_on_the_grid`, a recorded failure; a measure for depleted shots is the authors' decision). At
1.4 I_sat the surface at 30 a.u. lifts the 5–8 Up plateau by 0.64 decades and removes the end at l_max 300, as at 150 in
round 10: not an l_max effect, cause undetermined (`s1_converged_in_the_surface`, recorded). R = 20's end moves from
17.30 to 26.66 a.u. between l_max 150 and 300, so round 10's growth of the end from 0.35 to 1.4 I_sat (1.73) was not
converged in l_max: 2.67 at l_max 300, against 3.11 for the orbit model and 3.46 for the SFA. The papers state the
growth as not converged in the surface.

**S2 (argon photoelectrons in 3D on corrected grids).** With the absorber 2.5 quiver amplitudes beyond the surface the
partners move the plateau end by at most 1.25 % and its height by at most 6.5 %: converged. The end lies 3.4 and 5.5 %
below 10.007 Up + 0.538 Ip at 0.35 and 0.5 × 4.25 × 10¹⁴ W/cm², and 7.6–7.9 % below it at 0.6–0.8; against the SFA of
the same pulses with the p-shell depletion −0.8, −5.2, −7.0, −7.2 and −6.9 %. Both checks stated before the runs (6 %)
fail above 0.5 by 1–2 points (cell `sfa-3d-photoelectron-plateau-end`, inconsistent). Round 10's ends of 7.8 and 7.4 Up
at 0.7 and 0.8 were the absorber inside the excursion. The converged heights re-score round 8's plateau cells: 3D over
the first-Born SFA 156, 104 and 179 with the Yukawa core, 7.2, 4.3 and 6.5 with the Tong–Lin potential (round 8's grids:
228, 104, 299 and 10.5, 4.3, 10.8); over the QRS-corrected SFA 10.2, 5.8 and 5.2 (round 8's: 15.0, 5.8, 8.7). Both
cells stay inconsistent (`sfa-3d-photoelectron-plateau`, `qrs-3d-photoelectron-plateau`).

**S3 (xenon in 3D, replica 2).** Level H39.62 against replica 1's H38.56: a spread of 1.06 orders, just above the
one-order certificate (recorded); c = 1.478 and 1.419, both in the band of the single-mode models (1.1–1.8).

**S4 (the 1D TDSE and the 1000-cycle points).** With I_sat at 90 % ground-state depletion (2.26 × 10¹⁴ W/cm²) the 1D
TDSE's unbiased c is 1.209 [1.203, 1.216] (dense median) and 1.017 [1.004, 1.029] (peak envelope), within 0.003 and
0.04 of release 2.22.0's values derived from round 9's ensembles (the check holds); the stored 1.41 is retired. The
1000-cycle points with the dense median (W = 60): 1.199 with ADK (peak envelope 1.224) and 1.611 with the exact rates
(peak envelope 1.444).

**S5 (the expansion routes at fixed field).** At the field of α₀ = 14 with 400 and 784 driver photons (the coupling per
photon lowered, the driver conserved to 8 × 10⁻⁶) the order-2 Wigner route deviates by 0.009, 0.021, 0.052 and 0.82 at
H3–H9 with 400 photons and 0.006, 0.049, 0.155 and 2.04 with 784 (196 photons, round 9: 0.013, 0.068, 0.080, 0.145):
H3–H5 converge with the photon number (`s5_h3_h5_within_10pct` holds), H7 and H9 do not (recorded); the exact H9
amplitude halves at 784 photons. The merge's statistical error was NaN (it expected one per expansion order); the
analysis takes it from the four seeds, and the check fails with it as well.

**S6 (containers, level 2 and the workflows).** The image of `apptainer/ultrafastq-local.def` builds from the wheel
and prints its version, but its smoke records stopped at an import of the tilted-molecule solver: the image installed
the wheel without the perf extra and the solver imported numba's kernel by name. Level 2 on one node (32 processes):
52 of 74 rules reproduced, 15 differ, 5 failed, 2 skipped (JAX). The five failures and four of the differences are
reads of other rules' outputs without the order (eighteen pairs); timings, counts, flags and texts were compared; the
platform's round-off moved values by 10⁻¹⁰ to 3 × 10⁻⁴, the adaptive certificates that depend on it and ends that sit
at the threshold of the −25 dB measure: one of `m4e_focusing`'s 1600 nm table (0.5 I_sat, coherent light with Ks = 10,
30 mbar: the top of the grid on the workstation, H41 on Della), which `focused_end_measures` inherits, and two at the
top of `r1_universality`'s saturation curves (H287 against H147 at 2.1 × 10¹⁵ W/cm² and 16 cycles). On the workstation with
release 2.23.0 the three rules reproduce their stored values, `m4e_focusing` and `focused_end_measures` bit for bit and
`r1_universality` to 8 × 10⁻¹⁶ (four depletions and ionizations; every end identical); the clamp scan's stored points
lacked the keys the scan writes now and are stored again with them; the papers' step stopped
without pytest. The clamp workflow accepts `H_800_8c_M1_adk` (136 jobs); the trajectory workflow's accept rejects
`M4_adk_x0.35_n384_s0` (end 68.97 against 65.47): the reference is round 3's run with library 2.4.37, and releases
2.15.0–2.22.0 give the cluster's 68.97 bit for bit on the workstation. Release 2.23.0 installs the perf extra in the
image and makes the solver's numba import optional, adds the eighteen orders to `reproduce.toml`, ignores the keys that
measure the run, sets the round-off tolerances from these differences, stores the clamp scan's points again, and says
when pytest is missing; the trajectory scan's reference is rerun with the workflow and ingested in the next round.

**S7 (Phase A's two harmonic configurations).** Helium at 1600 nm and 3 × 10¹⁴ W/cm²: the l_max 312 partner within
0.89 dB, Qprop at l_max 250 within 0.94 dB: usable, QRS 4.03 dB rms. Argon at 1600 nm and 0.8 × 10¹⁴ W/cm²: the native
partners within 0.10 dB (l_max 150) and 0.04 dB (dt/2), but Qprop at l_max 150 lies 1.13 dB from them (1.10 at l_max
120): not usable, a code-to-code difference neither l_max nor the time step explains. The cell `qrs-3d-harmonics` is
complete with seven configurations: 3.42–4.57 dB rms against 3 dB, inconsistent (the Cooper minimum of argon at H53 in
both 3D/SFA and the QRS factor).

**S8 (argon's plateau with the Coulomb tail on S2's grid).** 3D over SFA × QRS with the tail cut at 20 a.u.: 8.58, 7.04
and 5.53 at 0.35, 0.5 and 0.7 (Phase A's grid: 16.5, 7.03, 7.79), decided by the R = 80 partners (−0.05 and −0.63 %):
inconsistent (cell `qrs-3d-photoelectron-plateau-coulomb`). The cut at 10 a.u. leaves 19.7, 9.2 and 6.7, so the
factor is not carried by the potential beyond 10 a.u.: it lies in the SFA's returning electrons. With the full potential
10.2, 5.8 and 5.2; the full over the cuts at 40, 20 and 10 a.u.: 1.12, 1.19 and 0.52 at 0.35.

**Round 10's stage B.** B3 (replicas 5–8 of R8-7, 512 shots): levels H91.06, H89.44, H90.00 and H91.38; with replicas
1–4 the eight spread by 5.56 orders (not certified), while c stays within 1.21–1.32 (0.07 of its median 1.25). B4 (R9-1's
finer pairs): at 5.93 × 10¹⁴ W/cm² dt/4 keeps the end and l_max × 1.5 moves it by 0.125 order (one step of the order
grid; not certified at 0.1); at 1.16 × 10¹⁵ and 2.5 × 10¹⁵ both partners' ends are capped by their output range:
undecided.

**The record `cluster_round10_supp`** (21 checks: 8 pass, 13 recorded failures) and the cells above carry these
results; S7 and S8 are in the record `cluster_phase_a`.

## What remains (after release 2.24.0)

- S1: the end of a fully depleted shot is the authors' decision `depleted_shot_end` (release 2.24.0: the midpoint end
  is an opt-in option, `docs/decisions.md`); the surface dependence at 1.4 I_sat goes to cluster round 11 (R11-4, the
  absorber starting at 140 and 200 a.u.; S1's runs started it at 127.6 a.u., 2.3 quiver amplitudes beyond R = 30).
- S2: the 7–8 % deficit of the converged 3D end above 0.5 × 4.25 × 10¹⁴ W/cm² against the law and the SFA is a finding;
  the plateau-height gap against the first-Born and QRS-corrected SFA stays open (Phase A, PA-3; Phase B, PB-2 and PB-5).
- S3: xenon's level needs two replicas of 96 shots (round 11, R11-5): under the policy's spread rule a third replica of
  the same size cannot certify two levels 1.06 orders apart.
- S5: the expansion routes at H7–H9. Release 2.24.0 compared the P route and the Wigner and Husimi averages at all
  orders (within 4.7 % at H3–H5; the best of them 16, 46 and 139 % off H9 at 196, 400 and 784 photons) and found that
  the model's absorbing mask, applied once per step, made the runs depend on the step; with an absorber of fixed
  strength per unit time the comparison at dt 0.05 is converged. Round 11 (R11-10) runs it in a box and an absorber
  twice as large.
- S6: level 2, the container's smoke records and the trajectory scan's reference with release 2.24.0 (round 11, R11-9).
- S7: argon at 1600 nm and 0.8 × 10¹⁴ W/cm² with the absorber twice as wide in both codes (round 11, R11-7).
- B4: the capped pairs at 1.16 × 10¹⁵ and 2.5 × 10¹⁵ W/cm² with twice the output range (round 11, R11-6). B3's level:
  the authors' decision `ensemble_level` (release 2.24.0: the mean's standard error, 0.65 orders, certifies it as an
  opt-in option; the policy's spread rule, 5.6 orders, stays the default).

## The plan as bundled

**The checks are stated here, before the runs.** Each family's "What it decides" gives the numbers and tolerances its
merge applies.

## Tasks

| Id | From | Task | Tasks | Core-h (scaled) | Priority |
|---|---|---|---|---|---|
| S1 | R10-3b | hydrogen's depleted single-shot end in 3D: the 2.8 I_sat shots of round 10 (l_max 200 and 300, R = 20) with tSURFF to 100 a.u. (34 Up), from round 10's surface records where they are still on the cluster; the surface pair at 1.4 I_sat at one l_max (R = 20 and 30, l_max 300); a third l_max (400) at 2.8 I_sat at priority 2. The axis spectrum only (the two Gauss–Legendre angles of round 10's rule nearest the axis), in energy chunks | 5 shots, 25 chunk tasks | ~60 (~95 if the records are gone) + ~55 | 1 (l_max 400: 2) |
| S2 | R10-2 | argon photoelectrons in 3D at 0.35–0.8 × 4.25 × 10¹⁴ W/cm², with the absorber at least 2.5 quiver amplitudes E₀/ω² beyond the surface: base l_max 150 at R = 60, partners l_max 200 (R = 60) and R = 80 (l_max 150), both channels | 30 | ~390 | 1 |
| S3 | R9-2 | xenon in 3D, replica 2: the 48 importance-sampled shots per mean that round 9 drew for it, at 0.35 and 0.5 I_sat, both channels | 192 | ~100 | 1 |
| S4 | R9-4 | the 1D TDSE's unbiased c with `clamp_factor` reading the ground-state depletion (both end measures); the 1000-cycle points with the dense-median end (W = 60, two rate models, two means) | 2 + 4 | ~20 + ~190 | 1 (1000 cycles: 2) |
| S5 | R9-5 | the expansion routes at fixed field: α₀ = 20 and 28 with the coupling 0.015 × 14/α₀ (the field of α₀ = 14, which round 9 ran), four seeds each | 8 | ~230 | 2 |
| S6 | R8-10–R8-12 | the containers (`apptainer/ultrafastq-local.def` from the release's wheel), level 2 of the reproduction on one node, the workflows with the corrected profiles | commands | ~40 | 1 |
| S7 | PA-2 | the two harmonic configurations Phase A could not use: He at 1600 nm and 3 × 10¹⁴ W/cm² (native l_max 312 against Phase A's l_max 250 run; Qprop at l_max 250) and Ar at 1600 nm and 0.8 × 10¹⁴ W/cm² (native partners l_max 150 and dt/2 of Phase A's run; Qprop at l_max 150) | 3 + 2 Qprop runs | ~10 + ~32 | 2 |
| S8 | PA-3 | argon's plateau with the tail of the potential cut at 40 and 20 a.u. on S2's grid at 0.35, 0.5 and 0.7 × 4.25 × 10¹⁴ W/cm², the cut at 20 a.u. with R = 80 at 0.5 and 0.7; the cut at 10 a.u. at the three intensities (priority 2); both channels; the full potential is S2's base | 16 + 6 | ~180 + ~60 | 1 (cut 10: 2) |

**Size.** About 1,290 scaled core-h in the arrays with round 10's records reused (291 tasks): priority 1 about 745,
priority 2 about 545. S6's commands (about 40) and S7's two Qprop runs (about 32) come on top. The estimates carry a
margin of 1.5 over the measured costs of rounds 9 and 10 and, for S7, of Phase A.
`make_tasks_round10_supp.py` prints the totals of the lists it writes and which S1 records it found
(`tasks/s1_records.json`).

## S1. Hydrogen's depleted single-shot end in 3D (from R10-3b)

Round 10's energy grid ended at 45 a.u. (15.3 Up) at 2.8 I_sat, where the spectrum had fallen only 1.1 decades below
its 5–8 Up median, so the end (2.5 decades below) lies beyond the grid. Its R = 30 partner at 1.4 I_sat flattened near
10⁻⁶ above 10 Up and its 5–8 Up median lay 0.64 decades above that of R = 20. Both runs of that pair used l_max 150,
and the cause of the difference is not determined. The surface record of every 2.8 I_sat shot is kept on the cluster
(`results_round10/r10_3b/f2.8_*_R20.npz.split/prop.npz`, 1.5 and 2.3 GB), so the spectrum to 100 a.u. needs only the
tSURFF of those records. **What it decides:** the 3D single-shot end at 2.8 I_sat (2.5 decades below the 5–8 Up
median, the first energy above 8 Up, on the axis spectrum smoothed over one photon energy, as round 10's merge and
`docs/round10_analysis.py` measure it) and the growth of the end from 0.35 to 2.8 I_sat against the orbit model's
(within 6 %, the model term of the C3 predictions' budget) and the zero-range SFA's. It is converged when l_max 300
moves the 2.8 I_sat end by at most 3 % from l_max 200 (and l_max 400 from 300, if run), and when R = 30 moves the
1.4 I_sat end by at most 3 % from R = 20 at the same l_max. The re-evaluated records must reproduce round 10's axis
spectra below 45 a.u. (within 0.01 decade, the precision of the stored extract).

## S2. Argon photoelectrons in 3D (from R10-2)

At 0.7 the two partners put the end 23–24 % above that of the base grid (l_max 100) and agreed within 0.6 %. The partners
changed the plateau height by +141 % (R = 80) and −40 % (l_max 150), and at 0.5 the l_max partner moved the end by
−5.4 %. Round 10's grids put the absorber at 100 a.u., 40 a.u. beyond the surface at R = 60 and 20 a.u. beyond R = 80.
That is less than the electron's excursion 2E₀/ω² (40–61 a.u. at 0.35–0.8): an electron that crosses the surface
outward can be absorbed before it returns through it, which tSURFF does not allow. Here the absorber starts at least
2.5 quiver amplitudes E₀/ω² beyond the surface, rounded up to 10 a.u. (120–160 a.u.). **What it decides:** the plateau end along the polarization (C3.1's
break point) within 6 % of 10.007 Up + 0.538 Ip at all five intensities, and within 6 % of the SFA of the same pulses
with the p-shell depletion (`docs/round10_local.py`). It is converged when both partners move the end by at most 3 %
and the plateau height (4–8 Up over below 2 Up) by at most 20 %. Every total yield is at most 1.

## S3. Xenon in 3D, replica 2 (from R9-2)

Replica 1 gave c = 1.42 [1.32, 1.46] (the level at 0.35 and 0.5 I_sat, H38.6). **What it decides:** the replica spread
of xenon's 3D level (within one order: certified) and both replicas' c against the band of the single-mode models
(1.1–1.8), with the end measure of release 2.22.0 (as `docs/round9_analysis.py`). Argon is not rerun: its ensemble
ends are the floors of its fully depleted shots, and another replica would repeat them.

## S4. The 1D TDSE and the 1000-cycle points (from R9-4)

**What it decides:** the 1D TDSE's unbiased c (dense median and peak envelope, importance sampling to 0.5 order) with
I_sat at 90 % ground-state depletion, against the value that release 2.22.0 derives from round 9's ensembles
(1.21 [1.17, 1.22]; peak envelope 1.05), within 0.1; and the dense-median c of the two 1000-cycle points with the
window W = 60, against their peak-envelope values (1.22 and 1.44).

## S5. The expansion routes at fixed field (from R9-5)

Rounds 7 and 9 raised α₀ at a fixed coupling, so the field grew with the photon number, and at α₀ = 20 2 % of the
electron ionized. Here the coupling is 0.015 × 14/α₀, so the field is that of α₀ = 14 (196 photons, which round 9 ran).
**What it decides:** whether the order-2 Wigner route converges at H3–H9 as the photon number grows at that field (196,
400 and 784 photons). It does if the relative deviation at each order is not larger at 784 photons than at 196 by more
than twice its statistical error, and H3–H5 are within 10 %.

## S6. Containers, level 2 and the workflows (from R8-10 to R8-12)

**What it decides:** the library's Apptainer image builds from the release's wheel without a registry, and
`ultrafastq version` and the smoke records run in it. Level 2 reproduces every rule on one node (32 processes, the
reproduction's tolerances). The clamp workflow runs with `profiles/della` without a group failure and accepts the
8-cycle point (`H_800_8c_M1_adk`), and the trajectory workflow runs to its end.

## S7. The two harmonic configurations Phase A could not use (from PA-2)

Phase A's cell `qrs-3d-harmonics` is inconsistent: its six usable configurations lie at 3.42–4.57 dB rms against the
3 dB stated. Two configurations were not usable. For He at 1600 nm and 3 × 10¹⁴ W/cm², the l_max partner (250 against
200) changed the peaks by 1.21 dB, and Qprop (l_max 200) lay 0.96 and 1.10 dB from the two. For Ar at 1600 nm and
0.8 × 10¹⁴ W/cm², Qprop and native differed by 1.10 dB, neither code had a partner, and halving Qprop's step changed
it by only 0.10 dB. S7 runs, with Phase A's own worker (`phase_a_workers.py`, copied unchanged) and Qprop driver, the
runs that decide both. Helium: native l_max 312, whose base is Phase A's l_max 250 run, and Qprop at l_max 250. Argon:
native l_max 150 and dt/2, whose base is Phase A's l_max 120 run, and Qprop at l_max 150. Qprop keeps Phase A's grids
otherwise (dr, r_max, the absorber, its time step dt/2 at 1600 nm). **What it decides:** under Phase A's rule, whether
each configuration is usable: the native partners change the peaks by at most 1 dB rms, and native and Qprop at the
base's l_max agree within 1 dB rms. If it is, its QRS rms enters the cell. The cell stays inconsistent whatever S7
gives, because a usable configuration above 3 dB already exists; S7 completes the table of eight. Documented: Qprop's
change from its Phase A run, and the Cooper minimum for argon.

## S8. Argon's plateau with the Coulomb tail on S2's grid (from PA-3)

Phase A's cell `qrs-3d-photoelectron-plateau-coulomb` is inconsistent: the 3D measure (the closed shell's axis
spectrum, 4–8 Up over 0–2 Up) with the tail cut at 20 a.u. lay 16.5, 7.03 and 7.79 times above the SFA's (round 8,
Tong–Lin core, depletion) times the QRS factor at x = 0.35, 0.5 and 0.7. PA-3 reused R10-2's grid, with the surface at
60 a.u. and the absorber from 100 a.u., so it shares the fault that S2 corrects: the excursion is 40.1, 47.9 and
56.7 a.u. at the three intensities. S8 repeats PA-3's cuts with S2's worker and grid: base l_max 150 at R = 60, the
absorber from 120 or 140 a.u., 600 a.u. of field-free propagation, tSURFF on 2000 energies to 16 Up and 24 angles.
The potential is switched off smoothly over 5 a.u. before 40, 20 or 10 a.u. (`tdse3d.TruncatedPotential`, as PA-3).
The full potential's member is S2's base run at the same x. **What it decides:** the cell on the corrected grid. The
3D measure with the cut at 20 a.u. over the SFA's times the QRS factor (`semiclassical.qrs.plateau_factor`, as PA-3)
is consistent within a factor 3 at all three intensities, inconsistent otherwise. The decision holds when the R = 80
partners at 0.5 and 0.7 move the cut-20 measure by at most 20 % (S2's height tolerance); otherwise the cell is
unconverged. Every closed-shell yield is at most 1. Documented: the full potential's measure over the three cuts' (the
tail beyond 40, 20 and 10 a.u.), each against Phase A's value. The cut at 10 a.u. (priority 2; the 3p energy moves by
2 × 10⁻⁵ relative) is also documented against SFA × QRS. If it lies within a factor 3 while the cut at 20 a.u. does
not, the potential between 5 and 20 a.u. (the returning electron's Coulomb focusing) carries the factor. If it does
not, the factor lies in the SFA's returning electrons themselves.

## The bundle (`cluster_bundle_round10_supp_v2.zip`; the first version, without S7 and S8, was `cluster_bundle_round10_supp.zip`)

- `make_tasks_round10_supp.py`: the task lines by priority and class (`--round10 DIR`: round 10's bundle directory,
  whose records S1 reuses).
- `round10_supp_workers.py`: one subcommand per family; S3 and S4 run round 9's worker (`round9_workers.py`, copied),
  S7 runs Phase A's (`phase_a_workers.py`, copied unchanged), S8 runs S2's worker with `--cut`.
- `merge_round10_supp.py`: the checks above, and round 10's stage B when its directory is given.
- `submit_round10_supp.sh` with `slurm_round10_supp_array.sh` and `slurm_round10_supp_merge.sh`.
- `common/check_env_round10_supp.py`.
- `reference/`: the numbers of rounds 9 and 10 that the merge compares with, from release 2.22.0's analyses;
  `reference/phase_a/`: Phase A's summary and the outputs S7 continues (unchanged, with their SHA-256 in
  `MANIFEST.json`).
- `cluster_phase_a.md`: Phase A's results.
- The library archive of release 2.22.0, and the operator prompt `CLAUDE_CODE_CLUSTER_PROMPT_ROUND10_SUPP.md`.
