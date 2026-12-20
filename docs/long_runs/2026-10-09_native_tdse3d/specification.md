# Cluster round 7: long runs for Pillars B and B1 (library 2.8.2)

Status: **returned 2026-10-09 and integrated in release 2.15.0.** Princeton Della, 2,093 tasks, 1,453 core-h; the operator's report, merge, calibration maps, measured costs and the raw extracts are in `docs/data/round7`. Release 2.15.0 re-merges the runs with the end flags of Pillar B0 (`docs/round7_analysis.py` → `docs/data/round7/round7_derived.json`, packaged as `benchmarks/data/cluster_round7.json`), adds the record `cluster_round7` (23 checks), and fixes what the round exposed in the library. What needs a rerun is in `docs/cluster_round9.md`.

## Results (returned 2026-10-09)

**What the round exposed in the library (fixed in 2.15.0).**
- **Output sampling of the 3D TDSE.** The 3D workers stored the dipole acceleration at 220 samples per cycle (Nyquist order H110). Every bright shot's end then fell at the top of the computed range: 4 of the 9 R7-10 ensembles, every R7-11 ensemble of argon, the argon and xenon single-atom ends above about 4 × 10¹⁴ W/cm² and 6 of the 8 convergence pairs. The merge's `spectrum_cutoff` returned H110 for them, and its argon c = 3.53 and xenon c = 0.137 are artefacts. `TDSEAtom3D(pts_per_cycle="auto")` (the default) now samples the output at max(400, 2.6 (N_c + 30)), the Pillar B0 headroom of the run's own cutoff, and warns (`OutputSamplingWarning`) when an explicit value falls below it. The re-merge flags each end with `measured_end` and uses none that is capped.
- **TDSE points in `clamp_factor`.** R7-7 passed the labels of the stored TDSE points (`exact (1D)`, `exact (3D TDSE)`) as SFA rate models and failed. `casestudies.medium_for_point` gives such a point its medium, and `clamp_factor` now names the remedy.
- **Sub-threshold shots at the (r, z, t) level.** Six of the 64 R7-12 shots (17.4 % of the importance weight) never reach 5 × 10¹² W/cm² in the jet and raised an error; the merge then dropped their weights. They radiate nothing: `macroscopic_hhg_rzt` returns zero yields with `below_threshold`. The source sampling is now `pts_per_cycle="auto"` (the headroom of the peak intensity, 160–640).
- **Saturation intensities of sampled curves.** The merge interpolated the depletion linearly in ln I between samples 26 % apart, which lies 2–3 % above the curve: D(ln I) is concave near saturation. `strong_field.calibration.saturation_from_curve` interpolates ln(−ln(1 − D)) monotonically. On the SFA grids it equals the root of the pulse-integrated rate to 10⁻⁴; on the 3D curves it gives argon 4.12 (merge 4.25) and xenon 1.42 (1.46) × 10¹⁴ W/cm².

**R7-1 (native 3D hydrogen at other pulses).** I_sat = 6.68, 3.46 and 2.67 × 10¹⁴ W/cm² at 4, 16 and 32 cycles (800 nm) and 3.67 × 10¹⁴ at 1600 nm (8 cycles). The 8-cycle, 800 nm map predicts all four without refitting: I_sat within 0.6–1.9 % and depletion within 1.2–3.0 % over 0.5–2 I_sat. These are the plan's targets (2 % and 5 %), so the predictive test passes. The uncalibrated `ppt_exact` misses I_sat by −8.6 % at 4 cycles, and ADK by −15 to −39 %. The four maps of the round are packaged: `hydrogen_800nm_{4,16,32}c_ppt_exact` and `hydrogen_1600nm_8c_ppt_exact`.

**R7-3 (the p-shell correction).** c of the s-state points is unchanged. The p-shell points move by 0.5–2.3 %: argon `ppt_p` 1.340 → 1.320, xenon `ppt_p` 1.247 → 1.253, argon at 1600 nm 1.379 → 1.411. Locally (`docs/round7_argon_grids.py`), the three argon grids of the experiment-facing, focusing, detection and observability tables were recomputed with the corrected rates, and those tables were rerun.

**R7-4 (estimators against a 10⁴-shot reference).** At the intensity level, the stratified and QMC intervals cover the reference in every replica at 512 shots, and their replica spread is 0.4–0.7 orders. Every estimator, plain Monte Carlo included, ends 0.5–1.1 orders below the reference at 0.35 I_sat and within 0.25 at 0.5 I_sat. This is a finite-sample bias of the end of the mean spectrum, not of the estimators. At the trajectory level, importance sampling of the pulse energy is unbiased within 1.9 standard errors at 512 waveforms. The plan's target, ends within half an order at a quarter of the cost of the 384-waveform seeds, is not met: at 128 waveforms the replicas spread by 2–5 orders (importance, QMC) and up to 20 (energy stratification).

**R7-5 (windowed kernel, completed locally by `docs/round7_windows.py`).** The cluster's windowed ends at the top of the range (H130) were the dense-median measure, not the kernel. The windowed kernel's broadband floor fills the valleys between the narrow lines of a long pulse, where the median of the plateau band lies. With both measures against the full kernel at 100 and 300 cycles:
- the peak-envelope end is within 0.1 order from a window of 1.5 cycles;
- the dense-median end needs 6 cycles at 100 cycles and 20 at 300.

The full kernel takes 380 s at 300 cycles; W = 1.5 takes 4 s.

**R7-6 (QED certificates).** The grid certificate of the seven-quanta ratio converges: R = 1.110, 1.182, 1.206, 1.223, 1.233 at spacings 0.15–0.025, last change 0.8 %. It lies 0.26 % below the local second-order limit 1.236. The Fock series at spacing 0.15 converges to R = 1.1097 (tail weight 3.6 × 10⁻¹²), the same point as the start of the grid series.

**R7-7 (unbiased clamp factors, 18 points).**
- Single-mode c (median end) moves by −0.095 to +0.050 from the midpoint-node values, and lies at 1.28–1.64 [1.17–1.41 with the peak-envelope end, which is below the median end at every point].
- The ten-mode intensity-level points move by +0.13 (ADK: 0.81 → 0.94) and +0.09 (PPT). That is outside the ±0.1 stated for c, so the stated node-quadrature uncertainty is widened.
- The 1D and 3D TDSE points failed (above); the long pulses waited for R7-5.
- The 1600 nm hydrogen points took 41–54 h, not the estimated 1.6 h. The SFA kernel costs (cycles × samples per cycle)², and the headroom sets the samples per cycle from N_c, which grows as λ³.

**R7-9 (propagated driver, 45 configurations).** The −25 dB ends move by at most one harmonic (2 orders). The plateau yields (H11–H31) change by up to 2.5× at 10 and 100 mbar, and H11–H61 by up to 4.9×.

**R7-10 (native 3D hydrogen against Qprop).**
- I_sat = 4.787 × 10¹⁴ W/cm² from 141 intensities, against Qprop's 4.786 (+0.03 %).
- The comparison rows agree with Qprop: depletion within 0.16 %, ends within 0.015 order, plateaus within 0.04 dB. The 2 × 10¹⁴ velocity-gauge end is capped, and its spectrum was not stored.
- The five uncapped Gauss-node ensembles are within 0.11 order of Qprop's.
- The tSURFF yield (1e14 W/cm²) is within 1.5 % of Qprop's i-SURFV, and the ATI spacing is within 1.5 % of ω.
- The ensembles at 2.0 and 2.5 × 10¹⁴ W/cm² and the importance ensembles are capped. N_c of their brightest shots reaches 122–573 against the Nyquist order 110.

**R7-11 (argon and xenon in 3D).**
- **Saturation.** I_sat = 4.12 × 10¹⁴ W/cm² for argon (closed 3p shell) and 1.42 × 10¹⁴ for xenon. That is 1.31 and 1.21 times the PPT p-shell rate's (3.14 and 1.18 × 10¹⁴). Argon agrees with round 4's provisional Qprop value (4.10 × 10¹⁴) within 0.4 %, and its m = ±1 populations at 6–12 × 10¹⁴ W/cm² agree with Qprop within 0.012. The velocity-gauge artefact of round 4 did not bias I_sat.
- **Maps.** `ar_800nm_8c_ppt_p_3d` and `xe_800nm_8c_ppt_p_3d` reproduce the curves within 2.9 and 2.0 % over 0.5–2 I_sat.
- **Xenon's ensemble ends** (48 importance-sampled shots per mean) are uncapped: H41.3 and H41.9 at 0.36 and 0.51 I_sat, level 41.6. Inverted through its single-atom curve this gives **c = 1.59 [1.48, 1.67]**, inside the band of the single-mode models. It rests on one replica, so it is provisional (not certified).
- **Argon's ensemble ends are capped**, so its 3D c is not determined.

**R7-12 ((r, z, t) level).**
- **Coherent drivers.** The (r, z, t) ends agree with the peak-intensity model (same configurations, propagated driver) within one harmonic in 21 of 24 configurations and within two in all.
- **BSV ensemble (0.5 I_sat, 10 mbar, +1 z_R, 58 shots).** The (r, z, t) end lies 14 orders above the peak model's (H57 against H43): H41 is 26 times and H61 36 times higher. Shots beyond N_c = 80 carry 6 % of the weight and 88–100 % of these yields.
- **What was ruled out locally (`docs/round7_rzt_pairing.py`):**
  - aliasing of the sources at 160 samples per cycle: at most 27 % at H61;
  - the envelope and CEP of the peak model's single-atom grid: sin² or the (r, z, t) model's Gaussian, at CEP 0 or averaged over four CEPs; all give H43;
  - the intensity of the dipole phase: the emission intensity of a depleted atom instead of the peak gives H43 too.
- **Open.** The difference is open; round 9 reruns the ensemble and decomposes it shot by shot.

**R7-13 (expansion routes with many photons).**
- **Convergence.** The order-0 Wigner deviation (median over H3–H9) falls from 1.32 at 36 driver photons to 0.71 at 64 and 0.12 at 109. At 109 photons H3 and H5 agree within 0.7 and 4.7 % (1–3 statistical errors); H7 (20 %) and H9 (88 %), near the cutoff, do not converge, and the first- and second-order corrections do not reduce them.
- **No photon loss.** The driver's photon number changes by less than 10⁻⁶ at all three photon numbers. The deviation is therefore not photon loss (round 6's reading); it is the slow convergence of the expansion in the driver's fluctuations for the steep high orders.

**R7-14 (CEP ensembles at 1600 nm, 47-point grid, current rates).** I_sat = 2.55 × 10¹⁴ W/cm² (the merge's linear interpolation: 2.61). One mode ends at H370–394 with c = 1.42 and R = 0.26 (CEP 0). The 1.52 modes and the Kern et al. weights give c = 1.35–1.36. Over the four CEPs, c moves by 0.01–0.02 and the level by 2–5 orders, against 22 orders on the 24-point grid of round 5. Single shots at the four CEPs agree within 1.5 orders up to 1.4 I_sat and part beyond 1.5 I_sat (34 orders at 2 I_sat); `docs/round7_extract.py` keeps their ends for the SM's table. The local grid recomputed with the current rates equals R7-14's CEP-0 grid to 2 × 10⁻⁶.

**Costs.** 1,453 core-h (estimate 975–1,785). No family ran more than twice its estimate except R7-7 (5.8 times: 287 against 50 core-h).

The plan of the round follows.

## R7-1. 3D hydrogen depletion curves beyond the calibration domain (B6, IC)

**Purpose.** The calibrated hydrogen rates (`rates/hydrogen_800nm_8c_ppt_exact`) are fitted to the one stored 3D curve: 800 nm, 8-cycle sin² pulse. Two uses:
- **Predictive test:** depletion within 5 % and I_sat within 2 %, without refitting.
- **Domain extension:** a joint refit that extends the calibration's domain.

**Runs.**
- Qprop 3.2 through the existing pipeline (`docs/cluster/qprop`). Depletion only, so the grids can be the coarser ones of rounds 2–3 for the ground-state population.
- Pulses: 4, 16 and 32 cycles at 800 nm; 8 cycles at 1600 nm.
- About 60 intensities from 10¹³ to 1.2 × 10¹⁵ W/cm² per pulse.
- About 150–300 core-h.

**Prerequisites.** Done (`strong_field.calibrate_rates`, `pulse_depletion`). A worker that writes the curves in the format of `tdse3d_hydrogen.json` remains.

## R7-2. 3D argon and xenon (SAE) depletion curves (B6)

**Purpose.** Calibrated p-shell rates (`rates/argon…`, `rates/xenon…`) on the corrected closed-shell base (`ppt_p`), as for hydrogen.

**Runs.**
- Qprop with a single-active-electron potential (Muller, or Tong and Lin).
- 8 cycles at 800 nm, about 60 intensities each.
- About 200 core-h.

**Prerequisites.** The SAE potentials in the Qprop driver (to check). The library side is done.

## R7-3. Recomputation of the stored p-shell results after the f(1, ±1) correction (2.6.0)

**Purpose.** The closed-shell argon rate rose by about 4 % near saturation; argon's I_sat (8 cycles, 800 nm) falls by 0.8–0.9 %. Every stored result computed with `adk_p` or `ppt_p` is to be recomputed and compared with its stored value:
- the argon and xenon points of `r1_universality.json`, single-mode and multimode, with c and I_sat;
- the argon grids `m3_grid_ar.npz` (800 nm), `m4_grid_ar1600.npz` (1600 nm, 47 points) and `m4e_grid_ar800_*.npz`;
- the experiment-facing, focusing, detection, observability and CEP tables built on them.

**Runs.** The 47-point 1600 nm grid and the ensembles on it dominate: about 100–200 core-h. The 8-cycle 800 nm points are cheap: minutes each.

**Report.** Old against new values. The manuscript is updated afterwards.

## R7-4. Variance-reduced SFA ensembles against a brute-force reference (B5, CF reference)

**Purpose.** The plan's check: the variance-reduced end agrees with a 10⁴-shot brute-force reference within its interval, at a tenth of the cost.

Since 2.6.1 the comparison also includes the library's default CDF-midpoint nodes, which are deterministic and biased low for tail-dominated orders (R7-7).

**Runs.**
- Hydrogen, 800 nm, 8 cycles; ADK and `calibrated:hydrogen_800nm_8c_ppt_exact`.
- Single-mode BSV at 0.35 and 0.5 I_sat.
- Reference: plain Monte Carlo, 10⁴ shots.
- Estimators: importance (κ from a pilot), stratified, QMC and control variates (ADK as control for the calibrated rate), each with 100–1,000 shots and 20 independent replicas.
- **Trajectory level (2.6.3).** M = 2, 4 and 10 equal modes at 0.35 and 0.5 I_sat. Compare a 10⁴-waveform plain reference with `run_experiment(mode="trajectory", estimator=...)`, using `energy-stratified`, `importance` (tilted pulse energy) and `qmc`, 20 replicas each.
  - The plan's target: ends within 0.5 order at a quarter of the cost of the present 384-waveform seeds.
  - Locally, on E[X⁴] at M = 3, importance sampling cut the spread 7.2 times and energy stratification 2.5 times.
- About 40–80 core-h (it was 20–40).

## R7-5. Windowed-kernel truncation certificates at 100 and 300 cycles (B6)

**Purpose.** The truncation of the windowed kernel (`excursion_max`), measured on the ends (target below 0.1 order).

**Runs.**
- Single-atom spectra and clamp-factor runs at 100 cycles with W = 3, 6 and the full kernel; at 300 cycles with W = 3 and 6.
- Hydrogen, ADK and `ppt_exact`.
- This then gives the 1000-cycle clamp factors with the windowed kernel, completing R6-7 for the long pulses.
- About 20–60 core-h.

## R7-6. Grid certificate of the seven-quanta ratio (B7)

**Purpose.** The certificate of the paper's Cauchy–Schwarz ratio R of the two-mode engine.

**Runs.**
- `qedhhg.grid_certificate(spacings=(0.15, 0.10, 0.075, 0.05, 0.025), fock_cutoff=7, tolerance=0.01)`.
- Round 4 ran 0.075 and 0.05 in 2.5 and 4.3 min; 0.025 takes about 10–20 min.
- **Adaptive Fock truncation (2.6.4).** On the same reference grid (spacing 0.15, 2 cycles): `qedhhg.adaptive_fock_cutoff(tail_weight=1e-8, observable_tolerance=0.01, confirm=2, start=2, max_cutoff=10)`.
  - It certifies the Fock cutoff by the photon-number tail and by the stability of R. On a reduced problem the tail fell below 10⁻⁸ at three quanta, while R still moved by up to 5 % per quantum up to seven.
  - About 1–2 core-h.
- About 3 core-h in all (it was 1).

## R7-7. Unbiased re-estimation of the stored ensemble ends, clamp levels and c (B5)

**Purpose.** The default ensemble quadrature (`NODE_SCHEME = "stratified"`, deterministic CDF-midpoint nodes) underestimates the tail-dominated orders of a BSV ensemble.
- **Closed-form check:** for a power-law response it is −62 % at p = 6.3 with 200 nodes, while the B5 estimators are unbiased (`tests/test_pillarB_ensemble_integration.py`).
- **Real response:** for the SFA (H, 800 nm, 8 cycles, ADK, single-mode BSV at 0.5 I_sat) the 24-node end is H68.8. Four unbiased estimators give H72.6–73.2: plain Monte Carlo (384 shots), importance sampling with κ = 4 and κ = 7, and random stratification (256 shots each), with 68 % intervals of ±0.5–1.5.
- **Effect on c:** `clamp_factor(estimator="importance")` gives c = 1.379 [1.341, 1.417] against 1.332 with the default. That is +0.05, inside the stated node-quadrature uncertainty of ±0.1, but the ends move by about 3 orders.

Every stored ensemble result should be re-estimated with an unbiased estimator, an interval and a certificate.

**Runs.**
- `clamp_factor(..., estimator="importance", tolerance=0.5, n_max=1024)` for the 18 single-mode points of `r1_universality.json` and the multimode points at 8 cycles. Each point: about 30 coherent runs and 2 × (64 … 1,024) shots.
- The experiment-facing argon set at 1600 nm (47-point grid; after R7-3), the macroscopic and observability tables, and the PDC, CEP and source-statistics tables.
- The long pulses (300 and 1000 cycles) with the windowed kernel (after R7-5).
- 8-cycle points take about 5–20 min each, 100 cycles about 3–6 h, and 300 cycles about 1–2 days, or less with the windowed kernel: about 150–300 core-h.

**Report.** For each point: the default and the unbiased ends, levels and c, with intervals and certificates. The manuscript is updated from them afterwards.

**Focal nodes (2.6.7).** The macroscopic tables are re-evaluated with at least 96 focal nodes.
- **The finding:** the default 24 log-spaced focal shells underweight the cutoff region of coherent light. Against the (r, z) model in the thin-jet limit (`hierarchy` cell `thin-jet-rz`), H39–H45 come out 1.6–4.4 times too low relative to the plateau at 2 × 10¹⁴ W/cm².
- **The effect:** the coherent −25 dB end of the observability record moves from H35.2 to H36.0. The BSV ends (shot-averaged) are unchanged.
- **Memory:** 512 shots with 384 focal nodes exceed memory; 96 nodes suffice.

**3D ensembles.** The Qprop ensembles of rounds 2–3 use the same midpoint nodes.
- **Re-estimation:** importance-sampled node sets, the 3D part of B5 with B1 or Qprop, planned with R7-1.
- **Control variate:** since 2.6.5, `experiment.run_control_variate` can use the calibrated SFA (`rate_model="calibrated:..."`) as the control of the 3D medium: a few 3D shots, paired with SFA shots on the same intensities, plus many SFA shots. The variance per order falls by 1 − ρ².
- **Sizing:** the number of 3D shots for a target interval follows from ρ, measured on the paired shots.

## R7-8. Solids: grid certificates and the first published reproductions (B2)

**Purpose.** The multi-band SBE solver (`solids`) passes its closed-form checks (velocity against length gauge to 8 × 10⁻⁵, second order in dt; Bloch frequency; unitarity). The production steps:
- **Certificates.** k-grid and time-step certificates (`uq.certify`) of the harmonic yields of a 2D model (a 200 × 200 grid, the plan's target size), and of 1D models up to 1,024 k-points with ensembles of 384 shots.
- **MP reproductions.** Published coherent HHG spectra of ZnO or GaSe with their published tight-binding parameters, dephasing times and pulses.
- **The Rasputnyi test (RD).** It needs a band model of LiNbO₃, from a Wannierization (`*_hr.dat`, a Wannier90 reader still to be written) or published parameters, under a pre-registered protocol.

**Runs.** The 2D certificates take 50–150 core-h (numpy). Each published reproduction takes a few core-h. The Rasputnyi test is to be costed with its band model.

**Prerequisites.** The solver and medium exist (2.6.2). Still needed: the parameter sets of the published materials, entered with their references, and the Wannier90 reader.

## R7-9. BSV ensembles through the propagated driver (B3)

**Purpose.** The paper's macroscopic results assume an unreshaped driver (thin target, analytic focus). Since 2.6.8, `propagation.harmonic_rz.macroscopic_hhg(driver="propagated")` reshapes the driver in the jet: Kerr, plasma lens, ionization losses, from the grid's own rate model. `macroscopic_hhg_ensemble` puts every BSV shot through it.
- **Single shots:** against the analytic focus with the same ionization (argon, 2 × 10¹⁴ W/cm², 1 mm jet 2 mm after a 50 µm focus), the plateau yields change by up to 30 % at 10 mbar, mostly through the plasma lens. At 100 mbar they change by up to a factor of 2–5: ionization losses lower the local peak intensity by about 9 % over 1 mm.
- **Ensembles:** for a 48-shot importance-sampled single-mode ensemble at 1.5 × 10¹⁴ W/cm² and 10 mbar, H41/H21 rises from 0.0083 [0.0069, 0.0099] to 0.0107 [0.0086, 0.0128].

**Runs.**
- The paper's macroscopic configurations (1 mm jets at 1 and 10 mbar, the observability record, the macroscopic tables) with `driver="propagated"`: 256–512 shots each, at least 96 radial points and 100 z steps.
- Scans of the jet position (−2 … +2 z_R), the pressure (1–100 mbar) and the mean intensity (0.2–1 I_sat).
- The experiment-facing argon set at 1600 nm, after R7-3.
- About 1–2 s per shot on one core: about 50–100 core-h.

**Report.** For each configuration: the ensemble yields and the −25 dB ends with the propagated and the analytic driver, with intervals. The difference is the effect of driver reshaping on the paper's observability statements.

**Prerequisites.** Time-resolved sources (the single-atom response along the pulse) are not yet in the model; the yields use the peak intensity at each point.

## R7-10. The native 3D TDSE against Qprop: remaining rows, saturation curve, ensembles (B1)

**Purpose.** The native solver (`ultrafastq.tdse3d`, `media.TDSEAtom3D`, length gauge, release 2.7.0) reproduces the stored Qprop rows at 1.0, 1.5 and 2.0 × 10¹⁴ W/cm²: depletion within 0.1 %, −25 dB ends within 0.01 order, plateaus within 0.07 dB (`docs/data/tdse3d_native_rows.json`). The rest of the stored 3D data is to be regenerated natively, so that Qprop becomes the independent check of plan Section 5.6.

**Runs** (one core each; about 58 ns per grid point and step; `TDSEAtom3D(pts_per_cycle=220)` with `grid="auto"`):
- **The 2.5 × 10¹⁴ W/cm² comparison row:** l_max 100, Δt 0.03, about 7 min.
- **The saturation curve:** the 25 intensities of `tdse3d_hydrogen.json` (`saturation.curve`), with I_sat at 90 % depletion against 4.79 × 10¹⁴ W/cm². The bands above 6 × 10¹⁴ W/cm² take 0.5–3 h each (l_max 150–200, Δt 0.01–0.005, r_abs = 3α).
- **The 16- and 24-node single-mode ensembles:** the stored node sets of `ensembles_bsv_single_mode`, against the stored ends within 0.2 order. The strongest nodes, up to 1.64 × 10¹⁵ W/cm², take 2–4 h.
- **Convergence pairs:** l_max and Δt on the strongest node of each band, as certificates (tolerance 0.1 order, 1 %).
- **Totals:** about 60 runs, 60–150 core-h.

- **Velocity gauge (2.7.1).** The comparison rows at 1.5, 2.0 and 2.5 × 10¹⁴ W/cm², and gauge-invariance pairs (length against velocity) at the strongest node of each band. Use `TDSEAtom3D(gauge="velocity")`, whose `auto_grid` halves Δt; the run at 10¹⁴ took 12 min on one core.
  - The velocity step costs about 20 ms per step at l_max 60 (2.6 ms for the length-gauge interaction), so a velocity row costs about 3–6 times a length row.
  - Long runs use the checkpointed segments (`TDSE3D.run(stop_after=..., resume=...)`), so single jobs stay within wall-time limits.
  - About 40–80 additional core-h.

- **ATI with tSURFF (2.7.5).** Hydrogen at 1 × 10¹⁴ W/cm², 8 cycles, velocity gauge on Qprop's grid (l_max 60), surface at 100 a.u. with the Coulomb tail switched off just inside it, about 1,000 a.u. after the pulse: `TDSE3D(...).run(..., surface=100, post_time=1000)`, then `tsurff_spectrum`.
  - Against the stored ATI (`tdse3d_hydrogen.json`, `ati_1e14`, Qprop i-SURFV): peak spacing within 1 % of ω, the energy where the yield falls below 10⁻³ (stored 1.035 a.u. = 4.72 U_p), the yield over 0.005–2 a.u. (stored 0.0138).
  - About 1–2 core-h (checkpointed segments keep the surface record).
- **Run store (2.7.2).** `TDSEAtom3D(store="<dir>")` stores every run under the hash of its specification; the merge step can share stores across jobs.

**Prerequisites.** Library 2.8.2 (the bundle's).

**Unbiased 3D ensembles (added before submission).**
- **Why:** the stored 3D ensembles (Qprop, 16–48 nodes) use nodes at CDF midpoints, which B5 found biased low in the tail. On the SFA this lowers the ensemble end at 0.5 I_sat by about four orders and c by 0.05.
- **The runs:** R7-10 adds 48 importance-sampled shots (tilt κ = 3) at 0.35 and 0.5 of the native 3D I_sat, FE-DVR, length gauge (96 tasks). R7-11's stage 2 uses the same estimator for argon and xenon.
- **What the merge reports:** the self-normalized weighted mean spectrum's end with a bootstrap interval and the effective sample size; for argon and xenon also the 3D clamp factor against the 3D single-atom curve.
- **The stored-node ensembles** remain as a code-parity check with Qprop.

## R7-11. Argon and xenon in 3D (B1.5)

**Purpose.** Since 2.7.3 the native solver runs the noble gases with the Tong–Lin potentials: closed p shells from the m = 0 and m = 1 channels, `TDSEAtom3D(TongLin("Ar"), shell="closed")`.
- **Static limit:** the argon rates are 0.62 of ADK, and the m-ratio confirms the p-shell correction of 2.6.0.
- **Missing quantities:** the saturation intensities, clamp factors and calibrated rates of argon and xenon, on which the experiment-facing argon results rest (and which R7-3 recomputes with the SFA).

**Runs** (length gauge, 800 nm, 8 cycles; FE-DVR since 2.7.6; one core per m channel):
- **Grid.** Use `TDSEAtom3D(TongLin("Ar"), shell="closed", radial="fedvr")`, with graded elements of 0.2 a.u. up to 2 a.u. and 2 a.u. outside, order 10.
  - About 1,000 points to 200 a.u., against about 16,000 for the uniform Δr 0.0125. Xenon is the same, against 32,000.
  - At 1 × 10¹⁴ W/cm² a closed-shell argon run took 8 min (264 + 227 s): closed-shell depletion 0.00591, against 0.00755 from the SFA's ppt_p (`docs/data/tdse3d_native_rows.json`).
  - The top band (1.2 × 10¹⁵ W/cm², l_max 150, Δt 0.01, r_abs 3α) takes about 1.5 h per closed-shell intensity.
- **Saturation curves:** argon and xenon, 20 intensities each, closed shell; the 3D I_sat (90 % closed-shell depletion) against the SFA's ppt_p value (3.138 × 10¹⁴ W/cm² for argon after the p-shell fix).
- **Calibration:** `calibrate_rates(I, tdse3d.depletion_curve(TDSEAtom3D(TongLin("Ar"), shell="closed"), I), name="argon_800nm_8c", base_model="ppt_p", ...)`, then `rate_model="calibrated:argon_800nm_8c"` for the strong-field scans (2.7.4: both are library calls).
- **3D clamp of argon:** `clamp_factor(Ip=0.5792, medium=TDSEAtom3D(TongLin("Ar"), shell="closed", grid=...))` with Δr 0.0125 grids.
- **Argon clamp:** the argon clamp factor in 3D with 24 nodes at 0.35 and 0.5 I_sat (closed shell), against the SFA's.
- **Convergence pairs:** Δr 0.0125 against 0.00625 (argon) at the strongest node.
- **Totals:** argon about 30–60 core-h; xenon about 30–60 core-h (FE-DVR; on the uniform grid they were 350–550 together).

**Report.** I_sat, c and the calibration maps, with certificates; the comparison with the SFA (ppt_p) values used in the paper.

## R7-12. Macroscopic HHG at the (r, z, t) level (B3)

**Purpose.** Since 2.7.7, `propagation.rzt.macroscopic_hhg_rzt` computes the harmonic source at every point (r, z) of the jet from the SFA (with depletion) on the local waveform of the propagated driver.
- **What changes:** this replaces the peak-intensity grid and the model dipole phase of `macroscopic_hhg` (R7-9). The driver's Gouy, plasma and Kerr phases and its reshaping, and the atom's own dipole phase, enter from first principles.
- **Checks so far:** in a thin jet the yields equal the focal integral of the sources (Parseval, 0.999–1.002), and the source phase follows q times the Gouy phase.
- **What the runs decide:** whether the peak-intensity model is enough for the paper's jets.

**Runs** (argon, ppt_p, 800 nm; 1 mm jet; w0 = 50 µm; 60 z-slices × 48 radii = 2,880 SFA runs per task):
- **Coherent:** 1 and 10 mbar × jet positions −1, 0 and +1 z_R × 0.5, 1, 1.5 and 2 I_sat (24 tasks).
- **BSV:** one ensemble of 64 importance-sampled shots at 0.5 I_sat, 10 mbar, +1 z_R (64 tasks; the shot intensities and weights are written into the task lines).
- About 0.4 h per task: about 44 core-h.

**Report.** The yields of H21, H41 and H61 against R7-9's peak-intensity model in the same configurations; the BSV ensemble yields with their bootstrap band.

## Lessons from round 4 (results arrived 2026-10-04)

- **Hydrogen ensembles.** Qprop's importance-stratified ensembles give c = 1.272 (level H91.4), inside the midpoint-node band, but single replica ends scatter by 7–9 orders at 0.5–0.7 I_sat. R7-10's 48 importance-sampled shots per mean, with bootstrap intervals, address that scatter, and its merge lists Qprop's ends at the same means.
- **Argon in the velocity gauge.** Qprop's velocity gauge at Δt 0.05 and 0.03 with the Tong–Lin core inflated the low-intensity depletion and floored the spectra. The native solver reproduces this, so the argon ensembles of round 4 could not be analysed.
  - R7-11 uses the length gauge on FE-DVR.
  - Its merge compares the native m = ±1 populations with Qprop's at ≥ 6 × 10¹⁴ W/cm² (Δt 0.01), and the native I_sat with Qprop's provisional 4.10 × 10¹⁴ W/cm².
  - The operator prompt has the matching stop-check.

## Lessons from rounds 5 and 6 (round-6 results arrived 2026-10-04)

**Round 5.** All tasks are settled except C3, the CEP ensembles at 1600 nm.
- **A2 (trajectory against intensity level at 1600 nm):** traced locally to the 24-point single-atom grid, which gave strong shots the 6 × 10¹⁴ spectrum. The 47-point grid closes the gap, and C1 was redone on it.
- **C3:** computed on the 24-point grid, so its c = 1.35–1.52 is biased. That grid also predates the p-shell rate fix of 2.6.0. **R7-14** recomputes the four CEP grids on the 47 points with the current library. It also gives the Kern-weight argon point that `clamp_factor` cannot compute (excluded from R7-3).

**Round 6** (`docs/data/round6`; findings in `docs/pillarA_status.md` and `docs/pillarB_status.md`):

| Task | Result | Round 7 |
|---|---|---|
| R6-1 | Moyal correction ∝ 1/n̄, negligible at the paper's photon numbers | complete |
| R6-2 | at 1–16 driver photons the expansion routes miss the driver's back-action (the stored amplitudes show physics, not a convention) | **R7-13**: α₀ = 6, 8 and 10.46, with the driver's photon loss |
| R6-3 | no harmonic entanglement at these couplings | complete |
| R6-4 | the positive-P average of the SFA diverges; the route now reports it (2.8.2) | no rerun: the outcome is the divergence |
| R6-5 | open-system sink = closed engine | complete |
| R6-6 | the excursion-time partition fails at ≥ 16 cycles (broadband floor) | no rerun until a non-cutting branch decomposition exists |
| R6-7 | the end measure moves c by up to −22 % | **R7-7** runs both measures, with B0 headroom and capped ends excluded |

## R7-13. Expansion routes against the exact QED, with small back-action (A1.4)

**Purpose.** Round 6 compared the Wigner and Husimi expansion routes with the exact `SingleModeQED` at α₀ = 1–4. The deviation there is the driver's back-action, so this repeats the test where back-action is small.

**Runs** (round 6's settings: 120 a.u. grid at spacing 0.4, 4 cycles, Δt 0.05, H3–H9, 128 samples, order 2):
- α₀ = 6, 8 and 10.46 at r = 0, and α₀ = 10.46 at r = 0.3, each with four seeds.
- Seed 0 also propagates the exact solution once. It stores the exact amplitudes and the driver's photon number before and after the pulse (`SingleModeQED.photon_number`, 2.8.2).
- 16 tasks, about 290 core-h (long class).

**Merge.** As round 6: equal-weight chunks, cumulative orders, |value − exact|/|exact|. It adds the trend of the order-0 deviation against n̄ = α₀² with round 6's rows, and the driver's relative photon change.

**Reading.**
- **Back-action confirmed:** the deviation falls roughly as 1/n̄ together with the photon change. The expansion is then validated asymptotically, and A1.4's IC check is met if the series converges at α₀ = 10.46.
- **A comparison problem:** the deviation stays constant.

## R7-14. CEP ensembles at 1600 nm on the 47-point grid (round 5 C3 redone)

**Runs.** Argon at 1600 nm with the experiment-facing settings: 13 cycles, `ppt_p` with the current p-shell rate, 1800 samples per cycle, depletion.
- Single-atom spectra on the 47 intensities of `m4_grid_ar1600.npz`, at CEP 0, π/4, π/2 and 3π/4.
- 16 tasks of 12 intensities, about 4 core-h.

**Merge.**
- I_sat from the CEP-0 depletion (90 %).
- For each CEP and for a uniform CEP (equal-weight average of the four spectra), the ensembles of `docs/m1e_experiment_facing.py`: one mode, 1.52 equal modes and the Kern et al. weights; ends at 0.35, 0.5 and 0.7 I_sat, level, c and R.
- Round 5's C3 values for comparison.

## The bundle (`cluster_bundle_round7.zip`)

The bundle runs every family the library can run now:

| Family | Content | Stage-1 tasks |
|---|---|---|
| R7-1 | native 3D (FE-DVR) instead of Qprop | 60 |
| R7-3 | | 5 |
| R7-4 | | 920 |
| R7-5 | | 30 |
| R7-6 | | 2 |
| R7-7 | ≤ 32 cycles, both end measures | 40 |
| R7-9 | | 90 |
| R7-10 | including 96 importance-sampled shots | 370 |
| R7-11 | stage 1 (stage 2: 384) | 72 |
| R7-12 | coherent and one BSV ensemble | 88 |
| R7-13 | the R6-2 follow-up | 16 |
| R7-14 | the round-5 CEP rerun | 16 |

**Size.** 1,709 tasks, about 710 core-h on the local estimates (calibrate first), plus 384 stage-2 tasks (about 150–250 core-h) for the argon and xenon ensembles after the first merge.

**Contents.**
- `round7_workers.py`: one subcommand per family, smoke modes, atomic outputs, skip-if-done.
- `make_tasks_round7.py`: runtime classes from scaled local timings.
- `submit_round7.sh`: SLURM arrays plus the merge; `STAGE=2` for R7-11.
- `merge_round7.py`: `summary_round7.json`, calibration maps, the stage-2 list.
- `common/check_env_round7.py`.
- The operator prompt `CLAUDE_CODE_CLUSTER_PROMPT_ROUND7.md`.
- A report template.
- Library 2.8.2.

**Not in the bundle:**
- R7-2 (subsumed by R7-11);
- R7-8 (needs published material parameters and a Wannier90 file of LiNbO₃);
- the Kern-weight argon point (its own script);
- R7-7 beyond 32 cycles (after R7-5).

**Changes from the plans above.**
- R7-1 now runs the native 3D solver instead of Qprop.
- R7-11 runs with FE-DVR.
- R7-10 assembles the stored 16- and 24-node ensembles from per-node tasks.

## Local follow-ups (no cluster)


## Totals

| Task | Core-h |
|---|---|
| R7-1 | 150–300 |
| R7-2 | about 200 (if the SAE potentials are available) |
| R7-3 | 100–200 |
| R7-4 | 40–80 |
| R7-5 | 20–60 |
| R7-6 | about 3 |
| R7-7 | 150–300 |
| R7-8 | 50–150 (plus the published reproductions) |
| R7-9 | 50–100 |
| R7-10 | about 185 (with the unbiased ensembles) |
| R7-11 | about 190–290 (stage 2 with 48 importance-sampled shots per mean) |
| R7-13 | about 290 |
| R7-14 | about 4 |
| R7-12 | about 45 |
| Total | about 975–1,785 |
