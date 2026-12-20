# Cluster round 11: what the cluster results of release 2.23.0 left for the cluster (library 2.24.0; returned 2026-10-31)

Status: **returned 2026-10-31 and integrated in release 2.26.0.** Princeton Della, 903 array tasks (none failed), R11-1's
seven TDCIS tasks in Phase B's directory (649 core-h), RMT's diagnosis (7.1 core-h) and its strong-field run (230 core-h
on 128 ranks), nine Luna.jl runs, a Qprop run and R11-9's commands: 1,523 core-h, from the bundle `cluster_bundle_round11`
of library 2.24.0 (item C0.1b of `docs/engine_roadmap_phase_c.md`; the operator procedure
`CLAUDE_CODE_CLUSTER_PROMPT_ROUND11.md`). The report, the merges (`summary_round11.json`, the merge of 2026-10-25 before
R11-1's runs, and Phase B's merge of PB-1 and PB-2 with the round's runs), the measured task costs, the commands' outputs
and the raw extracts are in `docs/data/round11` (`docs/round11_extract.py`, the deposit `cluster-round11-results`).
Release 2.26.0 re-analyses every family (`docs/round11_analysis.py` → `docs/data/round11/round11_derived.json`, packaged
as `benchmarks/data/cluster_round11.json`): the re-analysis reproduces the merges where they scored (R11-1, R11-4, R11-6,
R11-8, R11-10) and makes the comparison the merge left held (R11-2, with the sign of RMT's dipole fixed in 2.24.0). The
record `cluster_round11` (32 checks, 14 recorded failures), eight cells of the consistency matrix, the certificate of
xenon's 3D level, the two decisions that follow it, the manifest's orders and tolerances, and the trajectory scan's
reference (`docs/round11_ingest.py`) come from it.

## Results (returned 2026-10-31)

**R11-1 (xenon's strong-field TDCIS and PB-2's partner).** With the Hartree–Fock core of release 2.23.0 the six runs
complete (norm and the summed Krylov bound within the run check: at most 0.55 and 1.1 × 10⁻⁷) and end with the ground
state at 0.42–0.46, below the check's 0.5: Pabst and Santra's pulse saturates xenon in TDCIS, and no rerun with this
pulse can change it (`r11_1_runs_below_saturation`, recorded). Interchannel coupling raises the 90–110 eV yield 2.78-fold
and the largest 5 eV bin 4.37-fold at 97.5 eV (velocity form; the length form the same; 1.8 µm: 3.06 and 2.30), within
half a decade of the published order of magnitude. The e_cut partner (20 against 15 a.u.) moves the 90–110 eV yield by
+2.56 dB and the 60–125 eV yield by +1.51 dB, the l_max 150 partner by +0.36 and +0.006 dB (1 dB stated:
`r11_1_partners_within_1db`, recorded): the energy cutoff of the TDCIS basis is not converged near the giant resonance,
and the cell `tdcis-xenon-hhg-enhancement` is documented by its rule. PB-2's l_max partner (argon, x = 0.5) moves the
plateau by −0.12 % (15 % stated): `tdcis-argon-channels` is documented.

**R11-2 (RMT's strong-field start).** The diagnosis (100 steps on 64, 128 and 256 ranks of one node, 7.1 core-h) found no
start-up fault: the inner region reads in 0.7–1.6 s and a step takes 0.040 s on 128 ranks; a 1,000-step calibration
extrapolated to 187 core-h, and the 1.69 µm run took 1.79 h on 128 cores (230 core-h, 116,525 steps of 0.01 a.u., L_max
120, model `cis_equivalent`). Phase B's merge held the comparison for the sign of RMT's dipole, which release 2.24.0 fixed
from RMT's weak-pulse runs (harmonic yields do not depend on it); the re-analysis makes it with PB-1's rule: RMT and TDCIS
with interchannel coupling deplete xenon alike (ground state 0.43975 and 0.43971, 8 × 10⁻⁵ apart) but their harmonic
yields over 30–150 eV differ by 6.0 dB rms after a mean of −8.9 dB (velocity form 5.9 dB; 3 dB stated): the cell
`tdcis-xenon-hhg-rmt` is inconsistent. RMT keeps 1.18 times its 30–50 eV yield in 90–110 eV, TDCIS 0.16 times; with
TDCIS's e_cut partner 1.5–2.6 dB away and no partner of RMT's run, which spectrum is converged near the giant resonance
is open.

**R11-3 (Luna.jl in its tolerance).** On C10's three cases the library's UPPE lies 6.0–7.2 × 10⁻⁴, 2.1–3.1 × 10⁻⁴ and
1.2–1.4 × 10⁻⁴ from Luna.jl at rtol 10⁻⁸, 10⁻⁹ and 10⁻¹⁰ in the on-axis peak intensity (2 × 10⁻⁴ stated; the energies within
4.2 × 10⁻⁶ and the exit spectra within 0.0025 dB at every tolerance): Luna.jl approaches the library as its tolerance tightens, but its 10⁻¹⁰ run moves the
10⁻⁹ difference by 1.7–2.7 × 10⁻⁴, more than the quarter of the tolerance the cell's rule allows, so `uppe-luna` is
pending (`r11_3_c10_decided_at_rtol_1e9`, recorded). At rtol 10⁻⁹ Luna.jl's envelope limit falls by 0.511 from 20 to
40 fs (|0.511 − 1/2| = 0.011 against 0.15): `uppe-luna-envelope-limit` is consistent, the first-order limit that Luna.jl's
floor at rtol 10⁻⁷ masked.

**R11-4 (the surface question at 1.4 I_sat).** With the absorber at 200 a.u. (four quiver amplitudes beyond either
surface) R = 30 still lies 0.64 decades above R = 20 in the 5–8 Up median and has no end (its largest drop 1.95
decades), as with round 10's absorber at 127.6 a.u.: the absorber is not the cause of S1's surface dependence, which stays
open (`r11_4_absorber_was_the_cause`, `r11_4_end_converged_in_the_surface`, recorded). R = 30 with the absorber at 140
a.u. (S2's rule) equals R = 30 at 200 a.u. to 7 × 10⁻⁸ decade, so the rule suffices; R = 20 at 200 a.u. reproduces the
supplement's end, 26.664 a.u. With the midpoint end (decision `depleted_shot_end = midpoint`) the two surfaces end at
16.09 and 16.31 a.u., within 1.3 %, while the plateau stays 0.64 decades higher.

**R11-5 (xenon in 3D, replicas 3 and 4).** With 96 importance-sampled shots per mean the levels are H39.625 and H39.875
(a spread of 0.25 order): xenon's 3D level is certified to the policy's one order (certificate `3d_noble_gas_clamp`);
c = 1.478 and 1.492, inside the band of the single-mode models. With replicas 1 and 2 of 48 shots the four spread by
1.31 orders, and their shot-weighted mean, H39.53, has a standard error of 0.27: certified under either reading of the
decision `ensemble_level`.

**R11-6 (R9-1's pairs with twice the output range).** Remeasured with release 2.24.0's end, round 10's partners at
1.16 × 10¹⁵ W/cm² end at H150.75 and H150.875 (`ok`; stored as capped at H235) and at 2.5 × 10¹⁵ W/cm² at the top of their
range (floors). With twice the output range every run ends inside it: at 1.16 × 10¹⁵ the base, l_max × 1.5 and dt/4 all
end at H150.875 (certified); at 2.5 × 10¹⁵ the base ends at H759.1, dt/4 at H759.8 and l_max × 1.5 at H732.9: not
certified (`r11_6_pair_at_2p5e15_certified`, recorded).

**R11-7 (argon at 1600 nm with a wider absorber).** With the absorber 200 a.u. wide in both codes the native solver and
Qprop differ by 1.10 dB rms over the plateau, as with 100 a.u.; each code moves by less than 6 × 10⁻⁴ dB: the absorber
is not the cause of the code-to-code difference (recorded), and the configuration stays out of `qrs-3d-harmonics`.

**R11-8 (the (r, z, t) level with the exact source reading).** The six tasks with the reading of releases 2.12–2.23
reproduce round 9's yields exactly (the same orders, a relative difference of 0). With the exact reading the BSV end of
R9-3's 64 shots is H55 [55, 55] against the peak-intensity model's H43 (round 9: H51): the corrected reading widens the
difference from 8 to 12 orders (`peak-model-rzt-bsv`, inconsistent). Of the 24 coherent configurations, 19 of the 21
with an end in the range lie within 4 orders of the model; at 2 I_sat in the focus both pressures end at H65 against the
model's H77, and three configurations before the focus end at the top order H99 (`peak-model-rzt-coherent`, now
inconsistent; round 7's 24 at 160 points per cycle, with the old reading, agreed within 4). The reading moves the decided
coherent ends by at most 4 orders from round 9's.

**R11-9 (level 2, the container and the workflows).** The image of the release's wheel (perf extra installed) runs the
smoke records: 150 checks, no undocumented failure. Level 2 on one node (32 jobs, 3.0 h): 71 of 82 rules reproduced, 9
differ, 2 skipped (JAX), none failed; three rules read other rules' outputs without the order (`phase_c_full_tail_tdse`
and `phase_c_caustics` read `phase_b_orbits` and `phase_b_orbits_tdse3d`, `phase_c_r9_3_reading` reads
`round7_analysis`). The 71 reported differences by cause: the platform's round-off (`validation_suite`: 8 of 1,267
checks beyond 10⁻⁶, among them a Hartree–Fock residual near zero and K7's residual in units of its own round-off bound,
0.11 against 0.14; `phase_c_s5_exact_partners`), the platform's values near zero (`phase_b_manybody`), the run's timings
(`phase_a_engines`), two keys `a22_positive_p` keeps from earlier parts, the shot schedule of an adaptive certificate
(`certificates`), and ends at a threshold the round-off crosses (`m4e_focusing`, `focused_end_measures`,
`r1_universality`). Release 2.26.0 orders the three rules and sets the tolerances and ignore lists that take 61 of the
71 differences; the three threshold rules remain. The papers built on the recomputed results once pytest, poppler and two
TeX packages were added on the cluster (`make_fig_solids_ssh.py` needs `standalone.cls`, which TeX Live 2020 on Della
lacks). The clamp workflow accepted `H_800_8c_M1_adk` (its ingest unchanged); the trajectory scan reran with the
workflow (96 runs and the summary), and release 2.26.0 ingests it as the scan's reference (round 3's, with library
2.4.37, predated release 2.15.0's end measure): `docs/data/round11/ingest_trajectory_r11.md`. The bundle's merge read a
`rules` key where `ultrafastq reproduce --json` writes `steps`, so its level-2 counts read 0; the counts above are the
report's own.

**R11-10 (the expansion routes in a box twice as large).** Twice S5's box (240 a.u., the absorber 40 a.u. wide of fixed
strength per unit time) moves the exact electron–photon amplitudes by 3–9 % at H3–H5 and by 13–387 % at H7–H9, and the
routes by up to 2.5, against the 2 % stated: S5's box shapes the amplitudes the routes were compared with. In the doubled
box the routes deviate at H3–H5 by up to 0.13, 0.15 and 0.24 (196, 400 and 784 photons; 5 % stated) and the best of them
at H7 and H9 by 0.12 and 0.17, 0.11 and 0.47, 0.43 and 1.13 (10 % stated); a quarter of the step moves the 784-photon
exact amplitudes by at most 3.8 × 10⁻³ (1 % stated): converged in the step. The few-mode ensemble cell is pending until
a box converges.

## What remains (after release 2.26.0)

- R11-1 and R11-2: a converged TDCIS spectrum near xenon's giant resonance (e_cut 25 and 30 a.u.) and a partner of RMT's
  run (a larger L_max or outer region), before the 6 dB between the codes can be read; a pulse that does not saturate
  xenon for the enhancement cell (the authors' choice: the cell reproduces Pabst and Santra's pulse).
- R11-3: Luna.jl at rtol 10⁻¹¹ on C10's three cases, the partner its rule asks of the 10⁻¹⁰ runs.
- R11-4: the surface dependence at 1.4 I_sat is not the absorber; the surfaces at 25 and 40 a.u. and the time after the
  pulse would tell whether tSURFF's surface is crossed by electrons that return.
- R11-6: the pair at 2.5 × 10¹⁵ W/cm² with l_max × 2.
- R11-7: argon at 1600 nm, native against Qprop, with the radial step halved in both codes (the absorber is excluded).
- R11-8: the BSV difference of 12 orders between the (r, z, t) level and the peak-intensity model, which the corrected
  reading widened; the two coherent configurations at 2 I_sat in the focus (12 orders) and the three without an end in
  the range (a larger order range).
- R11-9: level 2 again with this release's manifest; `make_fig_solids_ssh.py` without `standalone.cls`.
- R11-10: S5's model in boxes of 480 and 960 a.u. (or a complex absorbing potential) until the exact amplitudes converge,
  then the routes; the Positive-P route of A1.4 waits for that box.

## The plan as bundled

Release 2.23.0 integrated the cluster results of Phases A and B and of round 10's supplement
(`docs/cluster_phase_a.md`, `docs/cluster_phase_b.md`, `docs/cluster_round10_supp.md`). Release 2.24.0 did locally what
needed no cluster: C2 and C3 against RMT from the returned base runs, the authors' four decisions as opt-in switches
(`docs/decisions.md`), the photoelectrons' check against eTraj.jl with the library's orbits computed in the run, the
quantum orbits at caustics against a full-tail reference recomputed here (C0.3), the harmonic sources per (r, z) from
response tables (C0.4), and the expansion routes at fixed field (S5). This round runs what needs the cluster.

Release 2.24.0 also fixed how the (r, z, t) level reads its sources (`propagation.rzt.macroscopic_hhg_rzt`,
`source_read="exact"`, now the default). Releases 2.12–2.23 interpolated the SFA's FFT samples at the harmonic orders.
Those samples are referred to the window's start while the emission lies near its middle, so their phase turns by
about π from one sample to the next, and the interpolated amplitude lay between 0.04 and 1.06 times the coefficient,
depending on where the order lay between two samples (a thin argon jet's yields at 0.008–0.87 of the exact reading's).
Cluster rounds 7 and 9 (R7-12, R9-3) ran that reading. R11-8 reruns R9-3.

Release 2.24.0 also found that the single-mode QED model (`qedhhg.SingleModeQED`) applies its absorbing mask once per
time step, so that halving the step doubles the absorption and S5's runs depended on the step. The opt-in
`qedhhg.ModelAtom.absorber_step` scales the mask to a fixed strength per unit time, equal to S5's mask at its step;
R11-10 uses it.

## Tasks

| Id | From | Task | Tasks | Core-h (estimate) | Priority |
|---|---|---|---|---|---|
| R11-1 | PB-1, PB-2 | xenon's strong-field TDCIS (six runs) and PB-2's l_max partner, which the Hartree–Fock kernel overflow stopped in Phase B (fixed in 2.23.0): Phase B's tasks, workers and merge, unchanged, with release 2.24.0 | 7 | ~2,340 | 1 |
| R11-2 | PB-1 | RMT's strong-field runs: the diagnosis of the two 256-rank calibrations that gave no step output; the 1.69 µm run if the calibration extrapolates within Phase B's limit | diagnosis, then 1 run | ≤ 150 (diagnosis) | 2 |
| R11-3 | PB-4 | Luna.jl at rtol 10⁻⁸, 10⁻⁹ and 10⁻¹⁰ on cell C10's three cases | 9 Luna.jl runs | < 5 | 1 |
| R11-4 | S1 | hydrogen at 1.4 I_sat (l_max 300) with the absorber at least four quiver amplitudes beyond the surface: R = 30 with the absorber at 140 a.u. (2.5 quiver amplitudes, S2's rule) and at 200 a.u., R = 20 at 200 a.u. | 3 shots, 6 chunks | ~33 | 1 |
| R11-5 | S3 | xenon in 3D: replicas 3 and 4 of R9-2 with 96 importance-sampled shots per mean (twice round 9's), both channels | 768 | ~430 | 1 |
| R11-6 | B4 | R9-1's pairs at 1.16 × 10¹⁵ and 2.5 × 10¹⁵ W/cm²: round 10's six B4 outputs remeasured with release 2.24.0's end measure; the base, l_max × 1.5 and dt/4 again with twice the output range, all at the same sampling | 6 | ~45 | 1 |
| R11-7 | S7 | argon at 1600 nm and 0.8 × 10¹⁴ W/cm²: the absorber twice as wide (200 a.u.) in the native run and in Qprop | 1 + 1 Qprop run | ~1 + ~12 | 2 |
| R11-8 | R9-3 | the (r, z, t) level with the exact source reading: R9-3's 106 tasks with release 2.24.0, and six of them with the reading of releases 2.12–2.23 | 112 | ~120 | 1 |
| R11-9 | S6 | level 2 of the reproduction with release 2.24.0 on one node, the container's smoke records, and the workflows: the clamp scan's accept, the trajectory scan's reference rerun and ingested | commands | ~45 | 1 |
| R11-10 | S5 | S5's model at fixed field in a box and an absorber twice as large: the exact electron–photon solution and the expansion routes at 196, 400 and 784 photons; the 784-photon exact solution at a quarter of the step | 7 | ~8 | 1 |

**Size.** About 634 core-h in the arrays (R11-4 to R11-8 and R11-10, 903 tasks) with the margin 1.3, plus R11-1's
seven long tasks in Phase B's directory (about 2,340, checkpointed), R11-2's diagnosis (at most 150), R11-9's commands
(about 45) and R11-7's Qprop run (about 12). The estimates scale the measured costs of round 9, of round 10's supplement and of Phases
A and B; calibrate first (prompt, step 2).

## R11-1. Xenon's strong-field TDCIS and PB-2's l_max partner (from PB-1, PB-2)

Phase B's six strong-field TDCIS runs of xenon (1.69 µm: full and intra coupling, the l_max and e_cut partners; 1.8 µm:
full and intra) and PB-2's l_max partner (argon at 0.5 × I_sat, full coupling) stopped at the Hartree–Fock kernel's
overflow at high multipoles (`hartree_fock.py:343`), which release 2.23.0 fixed. They run here as Phase B listed them, in
Phase B's directory, with Phase B's workers (`phase_b_workers.py`, `families/pb1.py`, `families/pb2.py`, unchanged) and
release 2.24.0. **What it decides:** Phase B's PB-1 and PB-2 rules, unchanged (Phase B's prompt, Sections 3.2 and 3.3):
the yield ratio full over intra in 90–110 eV against Pabst and Santra's enhancement (up to one order of magnitude within
half a decade), the partners within 1 dB of the window yields, and PB-2's l_max partner within its stated tolerance of
the base. Phase B's merge (`PHASE_B_FAMILIES=pb1,pb2`) scores them.

## R11-2. RMT's strong-field start (from PB-1)

Two 256-rank calibrations of RMT's strong-field run (`xe_hhg_1690nm_3targets`: L ≤ 120, about 1,100 channels) gave no
step output in 10 and 62 minutes (310.5 core-h). The inner region of L ≤ 120 is kept on the cluster
(`external_held/rmt/_inner/inner_3_L120`). **What it decides:** whether the 1.69 µm strong-field run is feasible. The
diagnosis runs the same input for 100 steps on the rank count RMT's documentation gives for this size, and on half and
a quarter of it, with RMT's timing output, and reports where the time goes (reading the inner region, setting up the
outer region, the first step). It stops at 150 core-h. If a calibration of 1,000 steps then extrapolates within Phase
B's limit of 20,000 core-h, the run follows at priority 2, after R11-1's 1.69 µm runs. The merge reads it with Phase B's
PB-1 rule (RMT against TDCIS: 5 eV bins of the yields over 30–150 eV within 3 dB rms after the mean).

## R11-3. Luna.jl converged in its tolerance (from PB-4)

At rtol 10⁻⁷ Luna.jl lay 1.7 × 10⁻³ from the library's UPPE in the peak intensity on C10's three cases, against a
tolerance of 2 × 10⁻⁴, and its rtol 10⁻⁸ partner moved that difference by 5.4 × 10⁻⁴ at 40 fs: Luna.jl was not
converged at 10⁻⁷. Its envelope-limit measure fell only from 2.79 × 10⁻³ to 2.25 × 10⁻³ from 20 to 40 fs. The three
cases (`c10_20fs`, `c10_40fs`, `c10_80fs`) run again at rtol 10⁻⁸, 10⁻⁹ and 10⁻¹⁰ with Phase B's driver
`run_luna_pb4.jl`, unchanged, and the same rate table. **What it decides:** the cells `uppe-luna` (C10's cases) and
`uppe-luna-envelope-limit` with Luna.jl at rtol 10⁻⁹, by Phase B's rules: each case within 2 × 10⁻⁴ (peak intensity),
2 × 10⁻⁵ (energy) and 0.2 dB (exit spectrum) of the library's UPPE, counted when Luna.jl's 10⁻¹⁰ partner moves each
measure by at most a quarter of its tolerance; |dI(40)/dI(20) − 1/2| ≤ 0.15 for the envelope limit. The 10-cm case
(consistent in Phase B) is not rerun.

## R11-4. The surface question at 1.4 I_sat (from S1)

At 1.4 I_sat (6.70 × 10¹⁴ W/cm²) round 10's supplement found that R = 30 raises the 5–8 Up plateau by 0.64 decades
over R = 20 and removes the end, at l_max 150 and 300 alike. The absorber of both runs started at 127.6 a.u. (the grid
rule's three quiver amplitudes): 2.3 quiver amplitudes beyond R = 30 and 2.5 beyond R = 20. An electron that crosses
the surface outward and is absorbed before it returns through it is lost to tSURFF. Here the absorber starts at 140 a.u.
for R = 30 (S2's rule: 2.5 quiver amplitudes beyond the surface, rounded up to 10 a.u.) and at 200 a.u. for R = 30 and
R = 20 (four quiver amplitudes), with S1's settings otherwise (l_max 300, length gauge, 8-cycle sin² at 800 nm, 300 a.u.
of field-free propagation, the axis spectrum to 45 a.u.). **What it decides:** whether the absorber causes the
surface dependence. With the absorber at 200 a.u. for both surfaces, R = 30 against R = 20: the 5–8 Up median within
0.1 decade and the end (2.5 decades below the median, the first energy above 8 Up, as S1) within 3 %: the absorber was
the cause, and the converged 1.4 I_sat end is R = 20's at 200 a.u. If the medians still differ by more than 0.1
decade, the absorber is not the cause. R = 30 at 140 a.u. tells whether S2's rule of 2.5 quiver amplitudes suffices
(its median within 0.1 decade of R = 30 at 200 a.u.). The ends are also reported with the midpoint measure of the
authors' decision `depleted_shot_end` (`docs/decisions.md`).

## R11-5. Xenon in 3D: two replicas of twice the size (from S3)

Replica 1 gave the level H38.56 (c = 1.42), replica 2 H39.63 (c = 1.48): 1.06 orders apart, against the certificate
policy's one order. The policy judges the replicas' spread (largest minus smallest level), so no third replica of
the same size can certify these two. Replicas 3 and 4 run with 96 importance-sampled shots per mean (twice round 9's
48), at 0.35 and 0.5 I_sat (I_sat 1.4245 × 10¹⁴ W/cm²), both channels of the closed 5p shell, with round 9's worker and
the seeds [92, replica, 100 x, 1] of round 9's rule. **What it decides:** xenon's 3D level is certified when replicas 3
and 4 lie within one order of each other (the policy's rule, for the larger replicas); both replicas' c against the band
of the single-mode models (1.1–1.8); and, for the authors' decision `ensemble_level`, the mean of the four replicas'
levels with its standard error (the replicas weighted by their shots).

## R11-6. R9-1's undecided pairs (from B4)

At 1.16 × 10¹⁵ W/cm² round 9's base and its partners (l_max × 1.25, dt/2) end at H150.75–H150.88 (`ok`, the output
range to H235), while round 10's finer partners (l_max × 1.5, dt/4) ended at H235, `capped`; at 2.5 × 10¹⁵ every run is
a floor at the top of its range (H447). Round 10's workers measured their ends with release 2.16.0's `measured_end`;
round 9's runs were remeasured by release 2.22.0's, which shortens the moving average at the ends of the range and
tells a range that is too short from a spectrum without an end. The two were not measured alike. The merge first
remeasures round 10's six B4 outputs (on the cluster: `results_round10/b4/`) with release 2.24.0's measure. Then the
base and both partners run at each intensity with twice the output range of the medium's rule (twice the samples per
cycle of `TDSEAtom3D(pts_per_cycle="auto")`), everything else as round 10's B4. **What it decides:** a pair is certified
when both partners end `ok` and within 0.1 order of the base, measured alike at the same output range (B4's rule); a run
that is `capped` again leaves the pair undecided, with the output range reported; a `floor` means the spectrum has no
end at that intensity, as for S1's fully depleted shots. The remeasured B4 outputs are reported beside the reruns.

## R11-7. Argon at 1600 nm: the absorber (from S7)

Argon at 1600 nm and 0.8 × 10¹⁴ W/cm²: the native partners lay within 0.10 dB (l_max 150) and 0.04 dB (dt/2), and
Qprop at l_max 150 within 0.03 dB of its l_max 120 run, yet the two codes differ by 1.13 dB. Both used an absorber of
100 a.u. from 176.3 a.u. (three quiver amplitudes; at 1600 nm the quiver amplitude is 58.8 a.u.): the native code's
mask and Qprop's r¹⁶ imaginary potential absorb differently over so short a width. Here both run with the absorber
twice as wide (200 a.u. from the same start): the native run as Phase A's base (`pa2`, l_max 120) and Qprop as Phase
A's dt/2 run (l_max 120). **What it decides:** with the wider absorber, the two codes within 1 dB (Phase A's rule, the
rms of the dB difference of the plateau harmonics after the mean): the configuration becomes usable for the cell
`qrs-3d-harmonics`; each code's own change from its 100 a.u. run is reported (the absorber was not converged if it
exceeds 0.5 dB). If they still differ by more than 1 dB, the absorber is not the cause.

## R11-8. The (r, z, t) level with the exact source reading (from R9-3)

R9-3 put the BSV end of the (r, z, t) level at H51 [51, 53], 8 orders above the peak-intensity model's H43 (round 7:
14), with the coherent configurations within two harmonics of it. The peak-intensity model reads band yields and is not
affected by the reading. Here R9-3's 106 tasks (64 BSV shots, 24 coherent configurations, 18 decomposition shots) run
with release 2.24.0, round 9's settings otherwise (`round9_workers.py r9_3` through this round's worker, which only
passes the reading), and six of them with `source_read="interp"`. **What it decides:** the cell `peak-model-rzt-bsv`:
the BSV end within 4 orders of the peak-intensity model's (the cell's tolerance); the coherent configurations within 4
orders (round 7's rule). The six reproduction tasks must reproduce round 9's yields (within 10⁻⁶ relative at every
order: the SFA path is otherwise unchanged since release 2.15.1); if they do not, the merge reports the differences and
the comparison is with the reproduced yields. On a thin jet the reading of releases 2.12–2.23 put the yields at
0.008–0.87 of the exact reading's, order by order (`docs/phase_c_engines.py`, part `rzt_table`). Release 2.24.0 also
computed the reading's factor at the jet's centre for every stored shot of R9-3 (part `r9_3_reading`): it ranges from
10⁻⁴ to 29 between shots and orders, so one point per shot cannot stand for the jet, and no local prediction of the
corrected end is made.

## R11-9. Level 2, the container and the workflows (from S6)

As round 10's supplement S6, with release 2.24.0: the container built from the release's wheel and the smoke records
inside it; level 2 of the reproduction on one node of 32 cores; the clamp scan's accept and the trajectory scan rerun
with the workflow and ingested (its reference predates release 2.15.0: round 3's run with library 2.4.37). **What it
decides:** the container's smoke records with an empty list of undocumented failures; level 2 reproduces every rule
(the checks `s6_*` of round 10's supplement, now with 2.24.0's round-off tolerances); the trajectory scan's accept with
the rerun reference.

## R11-10. The expansion routes at fixed field in a larger box (from S5)

Round 10's supplement compared the expansion routes with the exact electron–photon solution of S5's model
(`qedhhg.SingleModeQED`: four cycles at the field of α₀ = 14, with 196, 400 and 784 driver photons, the electron in a
box of 120 a.u. with an absorbing mask over its outer 20 a.u., the time step 0.05 a.u.), and release 2.24.0 added the
semiclassical response at the coherent amplitude (the P route) and its Wigner and Husimi averages by Gauss–Hermite
quadrature (`docs/phase_c_engines.py`, part `s5_routes`): they meet H3 and H5 within 4.7 % at all three photon
numbers, and the best of them deviates at H7 by 7.0, 4.2 and 11.2 % and at H9 by 16, 46 and 139 % (196, 400 and 784
photons; 10 % stated). Release 2.24.0 also found that S5's model applies its absorbing mask once per time step, so
that half the step doubles the absorption (it moved the exact H9 at 784 photons by 16 % and the P route's H9 by
7–22 %); with the mask scaled to a fixed strength per unit time (`qedhhg.ModelAtom.absorber_step`, equal to S5's
mask at dt 0.05) half the step moves the P route by at most 0.20 % and the exact amplitudes by at most 0.30 %, so
the comparison at dt 0.05 is converged in the step and in the photon points (twice the points: 10⁻⁸). The absorber itself remains: the long trajectories reach the mask (the quiver amplitude is
21.8 a.u., the mask starts 40 a.u. from the core). Here the exact solution and the routes run in a box of 240 a.u. with
an absorber 40 a.u. wide (the mask from 80 a.u.), with the absorber of fixed strength per unit time, at 196, 400 and 784
photons, and the 784-photon exact solution in S5's box at a quarter of the step (`round11_workers.py r11_10_exact`,
`r11_10_routes`; S5's runs and release 2.24.0's routes and partners are in `reference/s5_fixed_field.json`). **What it
decides:** S5's comparison stands when the doubled box moves the exact amplitudes and the routes P, W16 and Q16 by at
most 2 % at H3–H9; then the rules of the record `expansion_routes_fixed_field` in the doubled box: every route within
5 % at H3 and H5, the best of P, W16 and Q16 within 10 % at H7 and H9 (196, 400 and 784 photons). The quarter step
must move the 784-photon exact by at most 1 %. Reported: the deviations in both boxes and the quadrature's change from
12 to 16 nodes. The tasks are not checkpointed; the longest (784 photons in the doubled box) takes about 1.3 h.

## What the round leaves to the authors

The four decisions of `docs/decisions.md` stay the authors'. The surface records of Phase B (933 MB) stay on the
cluster until the authors confirm the integration.
