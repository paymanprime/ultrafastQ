# Cluster round 9: what round 7 left open, and the round-8 tasks that were never bundled (library 2.15.0; returned 2026-10-15)

Status: **returned 2026-10-15 and integrated in release 2.22.0.** Princeton Della, 1,198 runs (priority 1 complete;
of priority 2, R9-4, R9-5, R9-6 and R9-8; R9-2's replica 2, 384 tasks, held by the user on 2026-10-11; R8-3b
superseded by round 10's R10-3b and cancelled after 43 of its 90 tasks), 2,135.6 core-h, from the bundle of library
2.15.1. The operator's report and merge, the calibration map of R9-6 and the raw extracts are in `docs/data/round9`
(`docs/round9_extract.py` reads the returned archive, the deposit `cluster-round9-results`, without running any of its
code). Release 2.22.0 measures every end again with its end measure (below), re-analyses each family
(`docs/round9_analysis.py` → `docs/data/round9/round9_derived.json`, packaged as `benchmarks/data/cluster_round9.json`),
adds the record `cluster_round9` and fixes what the round exposed in the library. What still needs a run is in
`docs/cluster_round10_supp.md`.

## Results (returned 2026-10-15)

**What the round exposed in the library (fixed in 2.22.0).**
- **The end measure at the edges of the range.** `spectrum_cutoff` smoothed the log spectrum with a zero-padded moving
  average, which pulls the first and last two samples toward 0 dB, the spectrum's maximum. A floor at the top of the
  computed range then read as plateau and the end as the top: the workers flagged R9-1's velocity-gauge row at 2e14
  W/cm² (H200 against Qprop's H40.61) and 107 of R8-7's 512 shots as capped. `numerics.spectra.moving_average`
  shortens the window at the ends; `spectrum_cutoff(edges="shortened")` uses it and `measured_end` always does
  (`edges="zero"` stays the default of `spectrum_cutoff`, the measure of every stored table: on dense spectra with the
  headroom the two agree, on a grid of odd orders that starts at H11 the zero padding raises a plateau band's first
  samples and can move an end by one sample). The velocity row's end is now H40.625 (Qprop H40.612).
- **Capped or floor.** `measured_end(n_c_max=)` takes the strongest member's cutoff and tells a range that is too short
  (`capped`: the top lies below the headroom 1.3 (N_c + 30), or the strongest member's plateau is cut where its images
  can fold back onto the end) from a spectrum that does not fall 25 dB below its plateau before the top although the
  range has the headroom (`floor`). The fully depleted shots of R9-1, R9-2, R9-6 and R8-7 are floors, not capped ends:
  their plateau is gone, and more samples per cycle would not give them an end.
- **Not aliasing.** The decimated output of the FE-DVR solver (one sample every 30-40 steps, no low-pass filter) was the
  suspected source of argon's floors. Run locally at the brightest stage-1 intensity (argon's m = 1 channel, 2 cycles,
  1.5 × 10¹⁵ W/cm², `docs/round9_local.py`), the output at every step carries broadband content four decades below the
  plateau from the cutoff out to H450; the decimated output shows the same below its Nyquist order H300, within half a
  decade (0.8 decades in its last 20 orders, where the folding adds to it): the floor is the strongly ionized atom's
  emission, not an artefact of the sampling.
- **The 1D TDSE's saturation in `clamp_factor`.** `casestudies.clamp_factor` read I_sat from the medium's
  `ionization_fraction`: for the SFA the ground-state depletion, for the 1D TDSE the norm lost plus the population beyond
  |x| = 20, whose 90 % comes at 2.70 × 10¹⁴ W/cm² instead of the ground state's 2.18 × 10¹⁴. It now reads
  `ground_state_depletion` (the SFA's is the same number).
- **R8-10, R8-11, R8-12, R8-13** (Pillar E): below.

**R9-1 (native 3D hydrogen, output by the headroom).** The two ensembles that round 7 capped end at H96.375 and H95.125,
0.03 and −0.10 order from Qprop's (within 0.2: one node of each was flagged capped by the workers; with the measure of
2.22.0 eleven nodes are ok and five below N_c = 13). The velocity-gauge rows at 1.5, 2 and 2.5 × 10¹⁴ W/cm² lie within
0.015 order of Qprop's ends and 0.16 % of its depletion. The strong nodes' pairs: at 5.93 × 10¹⁴ and 1.16 × 10¹⁵ W/cm² the
time step moves the end by 0 and l_max (×1.25) by 0.125 order, just outside the certificate's 0.1; at 2.5 × 10¹⁵ the node
is a floor. Round 10's stage B (B4) runs l_max × 1.5 and dt/4 at the three nodes.

**R9-2 (argon and xenon in 3D).** Stage 1's five bright points per atom, rerun at the headroom, leave I_sat where round 7
put it (argon 4.120 × 10¹⁴, xenon 1.424 × 10¹⁴ W/cm²); of them argon's 5.97 × 10¹⁴ W/cm² point and xenon's three below
8 × 10¹⁴ have ends (xenon H58.75–87.4, near N_c), the fully depleted rest are floors. **Xenon:** replica 1 ends at
H37.1 [36.1, 38.1] and H40.0 [38.1, 40.4] at 0.35 and 0.5 I_sat, level H38.6, **c = 1.42 [1.32, 1.46]**, inside the
single-mode models' band, from one replica (not certified). **Argon:** the ensemble ends lie at H216 and H486, where the
shots whose own end is a floor (2.6 and 7.6 % of the weight) carry the whole spectrum: their broadband emission, not a
plateau, sets the ensemble's −25 dB end, so argon's 3D c is not determined by this measure. A second replica would not
change that; a measure of the harmonic comb's end that ignores a broadband floor would.

**R9-3 (the (r, z, t) level).** With the sources sampled by the headroom and the six shots below the jet's threshold
(zero yield) in the ensemble, the BSV end is H51 [51, 53]: 8 orders above the peak-intensity model's H43 (round 7: 14).
The difference shrinks but survives. The coherent configurations end at H25–67; the plasma/absorption decomposition (six
intensities, each effect switched off in turn) is in the derived data. The bundle's merge stacked the shots' order
lists, which the headroom makes ragged, and failed; the operator's copy took their union, as the analysis does.

**R9-4 (the remaining unbiased clamp factors).** With the dense-median end the unbiased c of the long pulses moves from
the stored midpoint-node values by −0.06 to +0.21 (100 and 300 cycles; with ppt_exact 1.84 and 1.74, against 1.63 and
1.57 stored); with the peak-envelope end by −0.29 to +0.07, the 1000-cycle points included (1.22 and 1.44). The 1D TDSE's
c, referred to its ground-state I_sat, is **1.21 [1.17, 1.22]** (dense median; 1.05 with the peak envelope), against the
stored 1.41: the importance-sampled ensembles end 2–4 orders below the midpoint-node ones. The 1D TDSE point is rerun with
the corrected `clamp_factor` in round 10's supplement (its four means referred to the ground-state I_sat).

**R9-5 (the expansion routes with more photons).** At α₀ = 14 (196 driver photons) the second-order Wigner route meets
the exact solution within 1.3 and 6.8 % at H3 and H5, 8 % at H7 and 14.5 % at H9 (round 7 at 109 photons: H7 20 %, H9
88 %). At α₀ = 20 (400 photons) the intensity is twice as high (the coupling per photon is fixed), 2 % of the electron
ionizes and H3 deviates by 30 %. The driver's photon change (−1.8 × 10⁻⁵ to −5.3 × 10⁻⁴, above the run's check of 10⁻⁵)
is the energy the ionized fraction takes: 6–13 photons per ionized electron. A test of the photon number at fixed field
scales the coupling as 1/α₀ (round 10's supplement).

**R9-6 (argon in 3D at 1600 nm, 13 cycles).** I_sat = 3.049 × 10¹⁴ W/cm²; the calibrated 800 nm map predicts it within
**+1.1 %** and the depletion within 1.8 % over 0.5–2 I_sat (the plain p-shell rate: −16.3 %): the map transfers. The
1600 nm map (`ar_1600nm_13c_ppt_p_3d`, rms ln Y 0.012) is packaged. Seven of the 16 points have ends (H93–221 up to
1.85 × 10¹⁴ W/cm²); from 2.23 × 10¹⁴ up the spectra are floors.

**R9-7 (round 8's output sampling).** Between 480 and 120 samples per cycle, the 3D amplitudes change by 1–6 % at H3–H5
and by up to a factor 9 at H15–H25: round 8's high-order 3D amplitudes do not hold. Round 10's R10-1, sampled at ≥ 400,
supersedes them (and its g2 contains round 8's at every order).

**R9-8 (the 1600 nm trajectory level with the corrected rates).** Ends H368.7, H379.7 and H405.1 at 0.35, 0.5 and
0.7 I_sat (four seeds), level H374.2, **c = 1.387**, R = 0.41 (round 5 with the earlier rates: c = 1.393, R = 0.35).

**R8-7 (the node certificate of the 3D clamp).** Four replicas of 64 importance-sampled shots per mean: levels H89.5,
88.2, 93.8 and 88.3, a spread of **5.6 orders** (each replica's bootstrap interval spans 3–8 orders): the level is not
certified to one order. Its c is: **1.21–1.32** (mean 1.25), against Qprop's 1.26 with 24–48 nodes, because the
single-atom end rises by about 70 orders per decade of intensity at the level. With the measure of 2.22.0, 26 shots are
floors (1.9–3.2 × 10¹⁵ W/cm², depletion ≥ 0.9997) and 387 have ends; the floors carry under 1 % of the weight and under
5 % of each ensemble's spectrum at its end. Round 10's stage B (B3) adds replicas 5–8 (21 of 512 shots returned so far).

**R8-8 (node certificates of the SFA clamp scans).** 192 against 384 nodes agree within one order at 1–2.5 × 10¹⁴ W/cm²
with ADK (four of six points) and at 2–2.5 × 10¹⁴ with the exact rates (two of six); below, the ends move by up to six
orders. The stored 12-node ends are off by up to 33 orders and the 48-node ones by up to 18 at the low intensities.

**R8-9 (the Qprop references).** Rebuilt from its tarball with the recorded flags, Qprop 3.2 reproduces the four rows
(ends within 0.002 order, depletions exactly), the 1s energies and the ATI run's yields exactly.

**R8-10 to R8-13 (Pillar E).** R8-10: the Qprop image builds and reproduces the 1s energy inside it; the library's image
does not, because its definition pulls `ghcr.io/ultrafastq/ultrafastq`, which is not published (`apptainer/ultrafastq-local.def`
builds from the release's wheel). R8-11: level 2 on 32 processes (40 min): 18 rules reproduced, 6 differ, 11 failed; the
s-state ADK control of `round7_argon_grids` compared spectra down to their floor at 10⁻⁸ relative (4.66 on another CPU),
and its failure removed the grids nine rules read; the dependency-order warnings name rules without their `after`.
R8-12: the profile's group `nodes` went to Slurm as one job with the summed resources (snakemake 9.27), the `--config`
option took the target as a value, and the accept steps rejected points whose stored values predate the end measure and
sampling the workflow uses. R8-13: the threaded kernels scale (the SFA batch 22 times on 32 threads); `perf run`'s
`parallel.map` started 192 processes for 24 shots.

## The plan as bundled

The round ran from 2026-10-10 from `cluster_bundle_round9.zip` (library 2.15.1, `ultrafastq_v2_164.zip`) with the
operator prompt `CLAUDE_CODE_CLUSTER_PROMPT_ROUND9.md`. Round 10, the final round (`docs/cluster_round10.md`, library
2.16.0), follows it: its stage B reruns what round 9 leaves open. Round 8's results (`docs/cluster_round8.md`, release
2.16.0) bear on two of round 9's families: R8-3b here repeats round 8's energy grids, which end at 14 Up of the mean,
below the ends of the strong shots, so its ensemble ends are reported but do not determine c_e (round 10's R10-3b tests
the 3D single-shot growth instead); and R9-7 measures the output sampling of R8-1, which round 10's R10-1 reruns at the
headroom.

Round 7 returned on 2026-10-09 (`docs/cluster_round7.md`). Three things it could not settle need runs again:
* **Capped ends.** Its 3D workers sampled the output too coarsely for bright shots, so the ends of those ensembles are capped.
* **The (r, z, t) BSV ensemble** differs from the peak-intensity model by 14 orders, and the causes tested locally do not explain it.
* **The long-pulse and TDSE points of R7-7** were not run.

Round 9 also reruns the experiment-facing trajectory level of round 5 (R9-8): it predates the correction of the p-shell
angular factor, and it is the last argon result of the papers that does.

Round 9 also carries the round-8 tasks that round 8 does not run. Round 8 runs from the bundle of library 2.12.9 (`ultrafastq_v2_141.zip`), started with that bundle's operator prompt: R8-1 to R8-6 in three stages (`docs/cluster_round8.md`). That bundle never contained R8-7 to R8-13, and it cannot build its stage C, the 3D part of R8-3 (R8-3b): `make_tasks_round8.py --stage C` reads the `ShotSet` that `sample_intensities` returns as a dict and stops with a `TypeError`. Round 9 carries R8-3b and R8-7 to R8-13 under the same ids. R8-1's output sampling is tested here first (R9-7).

**What changed in the library since round 7 (2.8.2 → 2.15.0) that the workers use.**
* `TDSEAtom3D(pts_per_cycle="auto")`: output at max(400, 2.6 (N_c + 30)) samples per cycle, the headroom of the run's own cutoff.
* `macroscopic_hhg_rzt(pts_per_cycle="auto")`: zero yields for shots below the jet threshold.
* `casestudies.medium_for_point`: the medium of a stored TDSE point.
* `GasJet(excursion_max=W)`: the windowed kernel in every response.
* `strong_field.calibration.saturation_from_curve`: I_sat of a sampled curve.
* `harmonic_rz.macroscopic_hhg(dipole_phase_intensity=...)`.

The merge flags every end with `measured_end` and uses none that is capped.

## Tasks

| Id | From | Task | Tasks | Core-h (scaled) | Priority |
|---|---|---|---|---|---|
| R9-1 | R7-10 | native 3D hydrogen with sampled output: the two capped Gauss-node ensembles (2.0 and 2.5 × 10¹⁴ W/cm², 16 nodes), the velocity-gauge rows with their spectra, the three capped convergence pairs with their base runs | 44 | ~25 | 1 |
| R9-2 | R7-11 | argon and xenon in 3D with sampled output: the single-atom points whose ends were capped, and two independent replicas of 48 importance-sampled shots per mean at 0.35 and 0.5 I_sat | 20 + 768 | ~10 + ~360 | 1 (stage 1, replica 1), 2 (replica 2) |
| R9-3 | R7-12 | the (r, z, t) level with source sampling by the headroom: round 7's 64 BSV shots and 24 coherent configurations, and a decomposition of the BSV difference shot by shot (plasma and absorption switched off in turn) | 64 + 24 + 18 | ~31 | 1 |
| R9-4 | R7-7 | the remaining unbiased clamp factors: the 1D TDSE point through its medium; the 100-, 300- and 1000-cycle points with the windowed kernel (peak-envelope end at W = 2; dense-median end at W = 6 for 100 cycles and W = 20 for 300 cycles), one mean per task | 2 + 24 | ~215 | 1 (peak envelope, 1D), 2 (median) |
| R9-5 | R7-13 | the expansion routes against the exact few-photon QED at α₀ = 14 and 20 (four seeds; r = 0, and r = 0.3 at α₀ = 20) | 12 | ~280 | 2 |
| R9-6 | R7-11 | argon in 3D at 1600 nm, 13 cycles (the experiment-facing pulse): the closed-shell depletion curve, its I_sat and calibration map, and the transfer test of the 800 nm map | 32 + 4 | ~240 | 2 |
| R9-7 | R8-1 | the output sampling of R8-1's amplitudes: argon in 3D (closed shell) at 0.5, 1 and 2 I_sat, H3–H25 from 480 samples per cycle and from every fourth sample (120, R8-1's setting) | 3 | ~3 | 1 |
| R9-8 | round 5 | the experiment-facing trajectory level (argon, 1600 nm, Kern et al. weights on envelope-weighted modes) with the corrected p-shell rates | 12 | ~42 | 2 |
| R8-7 | D-6 | the node certificate of the 3D clamp: four replicas of 64 importance-sampled shots at 0.35 and 0.5 I_sat (hydrogen), now with sampled output | 512 | ~330 | 1 |
| R8-8 | D-6 | node certificates of the SFA clamp scans at 96, 192 and 384 nodes | 36 | ~21 | 1 |
| R8-9 | D-7 | the Qprop references rerun from recorded commands (four rows and three 1s energies as tasks; the ATI run as a command) | 7 + 1 | ~3 | 1 |
| R8-10 | E-3 | the containers on the cluster | 2 (commands) | ~1 | 2 |
| R8-11 | E-4 | level 2 of the reproduction on one node | 1 node (command) | ~8 | 2 |
| R8-12 | E-5 | the workflows with `profiles/della` | commands | ~3 | 2 |
| R8-13 | E-7 | the batched kernels at 1–32 threads | commands | ~1 | 2 |
| R8-3b | C3.3 | the 3D part of R8-3, the electron clamp: hydrogen and argon (closed p shell, m = 0 and 1) at x = 0.35, 24 importance-sampled shots and six single shots for the inversion, angle-resolved tSURFF spectra (round 8's stage C, which its bundle cannot build) | 90 | ~75 | 3 (after round 8's R8-2) |

**Size.** 1,672 array tasks and about 1,630 scaled core-h (`make_tasks_round9.py`), of which priority 1 is about 655 core-h and priority 3 (R8-3b) about 75; R8-10 to R8-13 add about 13. Round 7 used 1,453 core-h against an estimate of 975–1,785. The estimates of R9-4, R9-5 and R9-6 are least certain: calibrate first, as in round 7.

## R9-1. Native 3D hydrogen with sampled output (from R7-10)

**Why.** At the 220 output samples per cycle of round 7 (Nyquist order H110), four of R7-10's nine ensemble ends, the 2 × 10¹⁴ W/cm² velocity-gauge row and six of the eight convergence pairs were capped. The importance ensembles at 0.35 and 0.5 I_sat are R8-7's, with four replicas instead of one.

**Runs** (`TDSEAtom3D`, `grid="auto"`, `pts_per_cycle="auto"`, length gauge on FE-DVR unless stated; the spectrum of every run is stored):
* the 16-node ensembles at 2.0 and 2.5 × 10¹⁴ W/cm² on round 7's node sets (`reference/r7_10_nodes.json`): 32 tasks;
* the velocity-gauge rows at 1.5, 2.0 and 2.5 × 10¹⁴ W/cm² on the Numerov grid: 3 tasks;
* the convergence pairs at 5.93 × 10¹⁴, 1.16 × 10¹⁵ and 2.5 × 10¹⁵ W/cm²: the base run, l_max × 1.25 and Δt / 2: 9 tasks.

**What it decides.** The native ends of the two ensembles against Qprop's (96.34 and 95.22) within 0.2 order; the 2 × 10¹⁴ velocity-gauge end against Qprop's 40.61 within 0.1 order; the 3D certificates (policy: 0.1 order, 1 % in depletion) of the strong nodes.

## R9-2. Argon and xenon in 3D with sampled output (from R7-11)

**Why.** Argon's ensemble ends at 0.35 and 0.5 I_sat were capped at H110, so its 3D c is not determined (the merge's c = 3.53 is an artefact). Xenon's ends were not capped: c = 1.59 [1.48, 1.67]. That value rests on one replica of 48 shots per mean, and its single-atom curve is capped above 3.2 × 10¹⁴ W/cm².

**Runs** (`TDSE3DFEDVR` with the Tong–Lin potentials, closed p shells from m = 0 and m = 1, the R7-11 grid rules, output by the headroom of each run's cutoff):
* **Stage 1.** The single-atom points whose ends were capped: argon at 5.98, 7.52, 9.47, 11.9 and 15.0 × 10¹⁴ W/cm²; xenon at 3.98, 5.01, 6.31, 7.94 and 10.0 × 10¹⁴ W/cm². Each point runs both channels: 20 tasks.
* **Stage 2.** Two independent replicas (seeds 1 and 2) of 48 importance-sampled shots (tilt κ = 3) per mean at 0.35 and 0.5 I_sat, with the library's I_sat of round 7's curves: argon 4.120 × 10¹⁴, xenon 1.424 × 10¹⁴ W/cm². Each shot runs both channels: 768 tasks. Replica 2 is priority 2: submit it once replica 1 has passed the checks.

**Merge.** The single-atom curve combines round 7's uncapped points with stage 1. Per atom, mean and replica, the merge reports:
* the weighted spectrum's end with its bootstrap interval;
* the replica spread, the certificate of the driver-ensemble policy (one order);
* the level and c, inverted through the curve.

**What it decides.** The 3D clamp factors of argon and xenon, certified or reported with their replica spread, against the SFA's (`ppt_p`: argon 1.32, xenon 1.25; unbiased 1.36 and 1.28) and the 3D hydrogen's 1.26. Argon is the experiment-facing atom.

## R9-3. The (r, z, t) level (from R7-12)

**Why.** For single-mode BSV at 0.5 I_sat (10 mbar, +1 z_R), the (r, z, t) model ends 14 orders above the peak-intensity model (H57 against H43), while the coherent configurations agree within two harmonics. Locally (`docs/round7_rzt_pairing.py`), none of the following moves the peak model's end:
* the aliasing of the 160-sample sources (at most 27 % at H61);
* the pulse envelope of its single-atom grid (sin² or the (r, z, t) Gaussian), at CEP 0 or averaged over four CEPs;
* the intensity of its dipole phase.

The shots beyond N_c = 80 carry 88–100 % of the (r, z, t) yields at H41–H61.

**Runs** (`macroscopic_hhg_rzt`, `pts_per_cycle="auto"`, 48 radii, 60 slices, 97 time points, argon `ppt_p`):
* round 7's 64 BSV shots (the same intensities and weights; the six below the jet threshold now return zero yields): 64 tasks;
* the 24 coherent configurations at the headroom sampling: 24 tasks;
* the decomposition, 18 tasks. Six single shots at 1.0, 2.0, 3.0, 5.0, 7.5 and 10 I_sat, at 10 mbar and +1 z_R. Each runs three times: as R7-12; with `plasma=False`; with `absorption=False`. The merge computes the peak-intensity model with the same switches on the same shots.

**What it decides.** Whether the BSV difference survives the corrected sampling and the zero-yield shots. If it does, whether it is the plasma, the absorption, or the source model of the bright shots (time-resolved emission on the rising edge against the peak intensity). This determines the error bar of the paper's emitted BSV ends.

## R9-4. The remaining unbiased clamp factors (from R7-7)

**Runs.** `clamp_factor(estimator="importance", tolerance=0.5, n_max=1024, headroom="b0", exclude_capped=True)`, each mean in its own task, so that every task fits a wall-time class. The merge forms the level and c from the two means and one of the identical single-atom curves.
* **The 1D TDSE point:** `medium=medium_for_point(point)`, both end measures: 2 tasks.
* **The long pulses**, with `GasJet(..., excursion_max=W)`:
  * peak-envelope end at W = 2: H_800_100c_M1_{adk,ppt}, H_800_100c_M2_adk, H_800_300c_M1_{adk,ppt} and H_800_1000c_M1_{adk,ppt}, 14 tasks;
  * dense-median end at W = 6 (the three 100-cycle points) and W = 20 (the two 300-cycle points), 10 tasks.
  * Round 7's R7-5 certified these windows: within 0.1 order of the full kernel. The 1000-cycle median end would need W of about 60 and is not run.
* **Runtime.** The SFA kernel costs (cycles × samples per cycle) × (window × samples per cycle). The headroom sets the samples per cycle from N_c of the brightest shot (R7-7's 1600 nm tasks ran 26–34 times their estimates for this reason). The estimates scale from round 7's measured 8-, 16- and 32-cycle tasks.

**What it decides.** Unbiased c with intervals at every stored single-mode point except the 3D one (R8-7). With them the paper's band of c rests on unbiased estimates throughout.

## R9-5. The expansion routes with more photons (from R7-13)

**Why.** At 109 driver photons the order-0 Wigner route agrees with the exact few-photon QED within 0.7 % at H3 and 4.7 % at H5 (one to three statistical errors), but not at H7 (20 %) or H9 (88 %). The first- and second-order corrections do not reduce the deviation at H7–H9. The driver's photon number changes by less than 10⁻⁶, so the deviation is not photon loss.

**Runs.** R7-13's settings (120 a.u. grid at spacing 0.4, 4 cycles, Δt 0.05, H3–H9, 128 samples, order 2) at α₀ = 14 and 20 (r = 0), and at α₀ = 20 with r = 0.3; four seeds each, with the exact solution and the driver's photon number from seed 0: 12 tasks. Round 7's tasks took 15–17 h at α₀ = 6–10.46, independent of α₀; calibrate α₀ = 20 first.

**What it decides.** Whether H7 and H9 converge as the photon number grows, so that the independent check of the expansion (A1.4) holds for every computed order or only for the low ones.

## R9-6. Argon in 3D at the experiment-facing pulse (1600 nm, 13 cycles)

**Why.** At 800 nm the 3D argon atom saturates 1.31 times above the PPT p-shell rate. The experiment-facing predictions (1600 nm, 13 cycles) still rest on PPT (I_sat = 2.55 × 10¹⁴ W/cm²). For hydrogen, the 8-cycle, 800 nm map predicted I_sat at 1600 nm within 1.7 % (R7-1); argon's transfer is untested.

**Runs.** Closed-shell depletion (m = 0 and m = 1) at 16 intensities from 6 × 10¹³ to 1.0 × 10¹⁵ W/cm² (0.2–3 I_sat if the 3D atom saturates 1.3 times above PPT, as at 800 nm): 32 tasks. The grid is the R7-1 1600 nm rule (l_max doubled), with a convergence pair (l_max × 1.25, Δt / 2) at the strongest point: 4 tasks. The excursion at 1600 nm sets the radial box (r_abs = 3α), which makes these the most expensive 3D runs of the round (up to about 34 h per channel).

**What it decides.**
* I_sat of 3D argon at the experiment-facing pulse and its calibration map (`ar_1600nm_13c_ppt_p_3d`).
* Whether the 800 nm map transfers (I_sat within 2 %, depletion within 5 %).
* With them, the experiment-facing ends and photon numbers with a rate anchored in 3D.

## R9-7. The output sampling of R8-1's amplitudes

**Why.** R8-1 (round-8 bundle) reads H3–H25 from 120 output samples per cycle (Nyquist H60). Driver samples above about 2 I_sat radiate beyond H60, and the sampled dipole folds that radiation back onto lower orders.

**Runs.** Argon in 3D (`TDSEAtom3D(shell="closed")`, FE-DVR, length gauge; both channels in one task) at 0.5, 1 and 2 × 4.12 × 10¹⁴ W/cm², output at 480 samples per cycle: 3 tasks. The merge compares the H3–H25 amplitudes from all 480 samples with those from every fourth (exactly R8-1's 120), with the Fourier integral of R8-1's `MediumResponse`. The SFA and the 1D TDSE run the same test in the merge.

**What it decides.** Whether R8-1's 120-sample amplitudes hold within the bootstrap spread of its g² (if not, R8-1 is rerun at 480).

## R9-8. The experiment-facing trajectory level with the corrected rates (from round 5, C1a)

**Why.** The trajectory level of the experiment-facing case (Kern et al. weights on envelope-weighted modes: H376–409, c = 1.39) ran in round 5 with the p-shell factor before its correction (release 2.6.0) and I_sat = 2.63 × 10¹⁴ W/cm². The intensity level, recomputed on the corrected grid (release 2.15.0), moved from c = 1.32 to 1.36 for the same weights and from 1.38 to 1.42 for one mode.

**Runs.** `run_experiment(mode="trajectory")` with 384 waveforms of the first eight Schmidt modes of `kern2026_preset` (K_eff = 1.524, as round 5), argon `ppt_p`, 1600 nm, 13 cycles, 1800 samples per cycle, at 0.35, 0.5 and 0.7 × 2.550 × 10¹⁴ W/cm², four seeds each: 12 tasks. Round 5 measured 3.15 h per task.

**What it decides.** The trajectory-level ends, level, c and R with the corrected rates, against round 5's and against the intensity level of the same grid. The Hermite–Gaussian variant (round 5's C1b, 75 core-h) is not rerun: the two shapes agreed within the seed errors.

## R8-3b. The 3D part of the electron clamp (round 8's stage C)

**Why.** R8-3 measures the electron clamp factor c_e on angle-resolved photoelectron spectra: an SFA part (R8-3a, round 8's stage A, running) and a 3D part (R8-3b, round 8's stage C). Round 8's bundle cannot build the 3D part: its task builder reads the `ShotSet` of `ensembles.estimators.sample_intensities` as a dict, and `np.asarray(ShotSet, float)` raises a `TypeError`. The environment check of round 8 runs the R8-3b worker but not that builder, so the defect shows only when stage C is built. Round 8's operator is not to repair it; the tasks run here.

**Runs** (round 8's worker with library 2.15.1; R8-2's setup): hydrogen on the uniform grid (dr 0.1) and argon with FE-DVR and the Tong–Lin core (both channels of the closed p shell), length gauge, eight-cycle sin² pulses at 800 nm, the surface at R = 60 a.u. (recorded at every time step) and 600 a.u. of field-free propagation; the length-gauge tSURFF spectrum on 1500 energies to 14 Up of the shot's mean intensity and 24 angles. Round 8's construction of the shots:
* at x = 0.35, 24 importance-sampled shots (κ = 3, `default_rng(800)`), with the 3D I_sat of round 7's curves (hydrogen 4.787 × 10¹⁴, argon 4.12 × 10¹⁴ W/cm², where round 8's stage B reads the merge's linear 4.25 × 10¹⁴ for argon);
* six single shots at 0.2, 0.5, 1, 2, 4 and 8 I_sat for the inversion (nodes 100–105);
* hydrogen one channel, argon m = 0 and 1: 90 tasks.

**Merge.** As round 8's merge of R8-3, so that the SFA part and the 3D part compare directly: the importance-weighted spectrum on the polarization axis and over all angles, its end under the scale-free and the fixed-reference measures, inverted through the single shots (whose ends must rise with the intensity) into the single-shot intensity with the same end; c_e is that intensity over the mean.

**Gate.** Priority 3: submitted when round 8's R8-2 has been merged and its length-gauge runs have total yields of at most 1, since R8-3b uses their setup. The velocity-gauge pair of R8-2 is reported but does not gate R8-3b, which runs in the length gauge.

**What it decides.** The 3D values of c_e against the orbit model's registered predictions (hydrogen 5.47, argon 5.89; the fixed-reference definition range down to 3.32 and 3.75), and, with R8-3a, whether the partial clamp holds beyond the orbit model: the first scores of the C3 predictions.

## R8-7 to R8-13

As specified in `docs/cluster_round8.md`, with library 2.15.1. R8-7 runs `TDSEAtom3D(pts_per_cycle="auto")`, so its bright shots are not capped; its shots are drawn from fixed seeds (`numpy.random.default_rng([87, replica, 35 or 50])`, κ = 2.5). R8-9 runs Qprop through a self-contained port of the round-2 adapter (the adapter in `docs/cluster/qprop` needs the round-2 bridge module, which the repository does not keep); its ATI run is a command, with the settings of `docs/data/tdse3d/ati_meta.json`. R8-10 to R8-13 are commands from a checkout of the release. R8-11 runs level 2 of release 2.15.1, which includes the argon tables recomputed with the corrected p-shell rates (release 2.15.0).

## The bundle (`cluster_bundle_round9.zip`)

* `round9_workers.py`: one subcommand per family, smoke modes, atomic JSON outputs, skip-if-done.
* `make_tasks_round9.py`: the task lists by priority and runtime class, with the estimates scaled from round 7's measured costs.
* `submit_round9.sh`: SLURM arrays and the merge; `PRIORITY=1|2|3`, `THROTTLE=N`.
* `merge_round9.py`: writes `summary_round9.json`, every end with its flag, no capped end in a level or c.
* `common/check_env_round9.py`: library 2.15.0 or later, NumPy, numba, and a smoke run of every family and of the merge.
* The operator prompt, a report template, `reference/` (round 7's node sets, shot lists, single-atom points and summaries, the 1600 nm grid, the stored Qprop references and points) and library 2.15.1.
