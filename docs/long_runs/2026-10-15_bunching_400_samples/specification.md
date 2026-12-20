# Cluster round 10: the final round (library 2.16.0; stage A returned 2026-10-15)

Status: **stage A returned 2026-10-15 (partial delivery at the user's request) and integrated in release 2.22.0.**
Princeton Della, stage A complete (119 tasks, 634 core-h; 647 with the start of stage B), from the bundle of library
2.16.0. Of stage B, B3 (replicas 5–8 of R8-7) returned 21 of 512 shots and B4 (finer pairs of R9-1) none by the
delivery; both were still running, and B1/B2 (R9-2's replicas 2–4) are held by the user. The report, the merge, the
operator's reading of R10-3b's axis spectra and the raw extracts are in `docs/data/round10` (`docs/round10_extract.py`,
the deposit `cluster-round10-results`). Release 2.22.0 re-analyses each family where needed (`docs/round10_analysis.py` →
`docs/data/round10/round10_derived.json`, packaged as `benchmarks/data/cluster_round10.json`), compares R10-2 with the
SFA of the same pulses (`docs/round10_local.py`), scores prediction 877f0f4a, and adds the record `cluster_round10`.
What still needs a run is in `docs/cluster_round10_supp.md`; stage B's outputs are merged when they arrive.

## Results (stage A, returned 2026-10-15)

**R10-1 (the 3D part of the C1 flagship at the headroom).** On round 8's 16 driver samples (2.125 × 10¹⁴ W/cm², the 3D
output at 400–430 samples per cycle) the 3D g2 is 12.2, 10.3 and 7.4 at H3–H7 and 3.3–6.0 at H9–H25. Against the
tolerance stated before the runs (|Δ log10 g2| ≤ 0.62): the 1D TDSE lies within it at every order (at most 0.33); the SFA
with depletion at H5–H25 but not at H3 (−0.73, as in round 8: a below-threshold order). The squeezing coefficient is
positive at every order in all three models. Round 8's 120-sample 3D g2 lies inside this round's bootstrap interval at
every order (at most 0.15 decades away, at H21), so R9-7's change of the high-order amplitudes does not reach g2.
**The flagship's answer in 3D:** depletion clamps the bunching the high orders inherit (g2 ≤ 6.0 at H9–H25, against
≥ 22.7 for the undepleted SFA).

**R10-2 (argon photoelectrons in 3D to 16 Up).** The plateau end along the polarization (C3.1's break point), against
10.007 Up + 0.538 Ip: −5.7 % at 0.35 and −0.1 % at 0.5 × 4.25 × 10¹⁴ W/cm² (the l_max partner −5.5 %), −8.2 % at 0.6
(base only), −7.6 % at 0.7 from the two partners, which agree within 0.6 % (the base, −25 %, is not converged) and −29 %
at 0.8 (base only). The check stated before the runs (within 6 % at every intensity, converged within 3 %) fails at
0.6–0.8. The yields stay at most 0.39. The partners also change the plateau height at 0.7, by +141 % (R = 80) and
−40 % (l_max 150). The grids put the absorber at 100 a.u., 40 a.u. beyond the surface at R = 60 and 20 a.u. beyond R = 80,
less than the electron's excursion 2E₀/ω² (40–61 a.u. at 0.35–0.8): an electron that crosses the surface can be
absorbed before it returns through it, which tSURFF does not allow. The SFA of the same pulses with the p-shell
depletion (`docs/round10_local.py`) ends 0.3–2.6 % below the law at all five intensities, the depletion moving it by
at most 1.7 %: the 3D deviations above 0.5 are not the law's. Round 10's supplement reruns all five intensities with the absorber 2.5
excursions beyond the surface, at l_max 150 with partners in l_max (200) and in the surface radius (80 a.u.).

**R10-3b (the growth of the depleted 3D single-shot end).** Hydrogen's single-shot end (2.5 decades below the 5–8 Up
median of its own backscattering plateau) rises from 9.98 to 13.0 and 17.3 a.u. at 0.35, 0.7 and 1.4 I_sat: a growth of
1.73 against the orbit model's 3.11 and the SFA's 3.46 over the same span; the 3D end at 0.35 I_sat (27 Up) lies far
above both models. At 2.8 I_sat the energy grid ends at 15.3 Up (45 a.u.), where the spectrum has fallen only 1.1 decades
(1.13 with l_max 300): no end on the grid, so the growth to 2.8 I_sat and the convergence pairs are undetermined. The
R = 30 partner at 1.4 I_sat flattens near 10⁻⁶ above 10 Up, and its 5–8 Up median lies 0.64 decades above that of
R = 20 (both with l_max 150); the cause is not determined. Round 10's supplement re-evaluates the 2.8 I_sat records,
which are kept on the cluster, to 100 a.u. (l_max 200 and 300; 400 at priority 2), and runs the surface pair at 1.4
I_sat at l_max 300.

**R10-5 (tilted H2+ in full pulses).** The two-centre minimum moves from H21 at 0° and 10° to H27 at 20° and 30° and H35
at 40°; the condition k R cos θ = π with the kinetic momentum gives 21.1, 21.8, 23.9, 28.2 and 36.0. Within two orders at
every angle but 20° (3.1 orders): the check stated before the runs fails there; every minimum lies inside the bracket
whose upper end adds Ip (40–55) once its lower end is widened by the two orders of the check (four of the five minima
lie below the lower end itself). The estimator (odd orders, the ratio smoothed over three, searched between H15 and 0.95
of the cutoff order, H39.5) resolves two orders, and its search band ends below the bracket's upper end at every angle,
so the runs do not test that end: the result is indicative of the kinetic reading. Converged in m_max and l_max (no
shift). Within that resolution the minimum follows the alignment in full 8-cycle pulses, unlike round 8's gated burst.

**R10-6 (prediction 877f0f4a).** The noise-induced even harmonic of aligned H2+ (H30 against √(H29 H31) per eps² at
relative intensity 10⁻⁴; eight phases; the 40-cycle flat top) is **1.135 × 10⁻² ± 17.8 %**, linear in eps² within 1.6 %,
the window converged (+1.2 %), the numerics within 18 % (dt/2 −8.1 %, l_max 60 −17.8 %). The prediction registered
2.494 × 10⁻³ with a budget of 8.2 × 10⁻⁴ (its model terms, systematic ranges): the measurement is 4.55 times larger, a
pull of 4.4 under the registered rule (|pull| ≤ 2) and outside the band the ranges allow: **prediction 877f0f4a fails**
(scored in `benchmarks/data/predictions`). Round 8's post-hoc value was about
10⁻².

## The plan as bundled

The round ran from `cluster_bundle_round10.zip` (library 2.16.0) with the operator prompt
`CLAUDE_CODE_CLUSTER_PROMPT_ROUND10.md`. It was planned as the last cluster round, with what it does not settle reported
as open in the papers; its supplement (`docs/cluster_round10_supp.md`) reruns what its results left undecided by its own
settings.

Round 8 returned on 2026-10-10 (`docs/cluster_round8.md`, release 2.16.0). Its merge used measures or designs that did
not answer its questions: R8-2's end found the direct electrons' edge, R8-3's energy grids stopped at 14 Up of the mean
intensity (and its SFA time steps aliased the strong shots' spectra), R8-4's shares used the total spectra, R8-5's minimum
finder followed interference fringes, and R8-6's reference check divided by an odd harmonic at the two-centre minimum.
Release 2.16.0 re-analyses every family (record `cluster_round8`), fixes the SFA's time step (the alias condition), gives
the SFA the 3D TDSE's potential and a zero-range core (`core=`), and checkpoints the FE-DVR solver. With the zero-range
core the SFA's rescattering costs as much as its direct amplitude, so the SFA part of the electron clamp no longer needs
the cluster: release 2.16.0 computes it at the registered configurations and scores the C3 predictions with it
(`docs/c3_sfa_clamp.py`, `docs/c3_score_predictions.py`). What round 8 could not decide, and what round 9 may leave
open, runs here.

**The checks are stated here, before the runs.** Each family's "What it decides" lists the numbers and tolerances its
merge (`merge_round10.py`) applies. Where round 8 set a tolerance after its results (R8-1, R8-2), this round's runs test
the same quantity against the tolerance stated now.

## Tasks

| Id | From | Task | Tasks | Core-h (scaled) | Priority |
|---|---|---|---|---|---|
| R10-1 | R8-1 | the 3D part of the C1 flagship again, with the output sampled by the headroom: round 8's 16 driver samples (the same 80 rows), 3D TDSE, 1D TDSE and SFA | 48 | ~58 | 1 |
| R10-2 | R8-2 | argon photoelectrons in 3D at 0.35, 0.5, 0.6, 0.7 and 0.8 × 4.25 × 10¹⁴ W/cm², energies to 16 Up; partners in l_max (× 1.5, at 0.5 and 0.7) and in the surface radius (80 a.u., at 0.7) | 16 | ~67 | 1 |
| R10-3b | R8-3 | the growth of the depleted single-shot end in 3D: hydrogen at 0.35, 0.7, 1.4 and 2.8 I_sat, tSURFF to 45 a.u.; partners in l_max (× 1.5, at 2.8) and the surface radius (30 a.u., at 1.4); 8 cores each | 6 | ~1,200 | 2 |
| R10-5 | R8-5 | tilted H2+ in full 8-cycle pulses at 780 nm, 2 × 10¹⁴ W/cm²: 0–40 degrees, partners in m_max (14, at 30 and 40) and l_max (60, at 40), and the same-Ip atom | 9 | ~150 | 2 |
| R10-6 | R8-6 | aligned H2+ with a weak 2ω field: eps = 0.005, 0.01, 0.02 at eight phases (20 cycles), eps = 0.01 in a 40-cycle flat top, the numerics at dt/2 and l_max 60; scores prediction 877f0f4a | 40 | ~24 | 1 |
| B1–B4 | round 9 | stage B, after round 9 is merged: every round-9 task without an output rerun; replicas 3–4 of R9-2 for an atom that did not certify; replicas 5–8 of R8-7 if the 3D hydrogen level did not certify; finer pairs (l_max × 1.5, dt/4) of R9-1 intensities that did not certify | contingent | up to ~600 | B |

R8-4 needs no cluster: its open questions were answered locally (`docs/round8_local.py`, `docs/round8_analysis.py`).
Nor does the SFA part of R8-3 (above). The 3D electron clamp of the registered configurations (single-mode BSV) is not
run: its ensemble ends lie at 40–60 Up of the saturation intensity (orbit model), which the 3D runs cannot reach with
converged partial waves; R10-3b tests the orbit model's single-shot growth in 3D instead.

**Size.** Stage A: 119 array tasks and about 1,500 scaled core-h (priority 1 about 150; priority 2 about 1,350, of which
R10-3b about 1,200, its l_max partner at 2.8 I_sat 720); stage B is contingent on round 9's outcome
(`make_tasks_round10.py --stage B`). Calibrate first (prompt, step 2).

## R10-1. The 3D part of the C1 flagship at the headroom (from R8-1)

**Why.** R8-1 read the harmonic amplitudes H3–H25 from 120 output samples per cycle (Nyquist order H60). Driver samples
above about 2 I_sat radiate beyond H60, and the sampled dipole folds that radiation back onto lower orders. Round 9's R9-7
measures the size of the effect; this round removes it. The tolerance of the IC checks was never stated before round 8's
results returned; it is stated here.

**Runs.** Round 8's plan (`reference/r8_1_points.json`, sha256 recorded in the merge): 16 stratified Wigner samples of
single-mode BSV at 2.125 × 10¹⁴ W/cm², 80 driver rows. Each task evaluates one sample's five rows with one model:
* 3D TDSE (argon, closed 3p shell, FE-DVR, Tong–Lin, length gauge, R7-11's grid), `pts_per_cycle="auto"` (at least 400
  and 2.6 (N_c + 30) of each row's peak field);
* 1D TDSE (soft core a = 1.189276) and the SFA with depletion, at 960 samples per cycle.

**What it decides** (merge: `r10_1`).
* **IC checks of C1:** |log10 g2(1D) − log10 g2(3D)| ≤ 0.62 and |log10 g2(SFA) − log10 g2(3D)| ≤ 0.62 at every order
  H3–H25. 0.62 is the largest SFA–1D difference of the local flagship runs at one absolute intensity (1.573 × 10¹⁴
  W/cm²).
* **Round 8's sampling:** round 8's 3D g2 against this round's, order by order, and whether each lies inside this round's
  bootstrap interval.
* **The flagship's answer in 3D:** the largest 3D g2 at H9–H25 below 22.7 (the smallest undepleted SFA g2 of the local
  flagship), and the squeezing coefficient positive at every order in every model.

## R10-2. Argon photoelectrons in 3D, extended (from R8-2)

**Why.** Round 8's plateau end followed 10.007 Up + 0.538 Ip within 3.2 and 4.9 % at 0.35 and 0.5 × 4.25 × 10¹⁴
W/cm², but lay 20 % below it at 0.7, where the plateau rises by half a decade at 6.5–8 Up and its energy grid ended at 12
Up (C3.1's window reaches 1.4 times the classical end, 14 Up). The grid rules of l_max were set for harmonic spectra; the
length gauge needs more partial waves, and the photoelectron spectra at 10–16 Up were never tested for convergence.

**Runs.** `TDSE3DFEDVR` (Tong–Lin argon, m = 0 and 1 of the closed shell, length gauge, `auto_grid`), 8-cycle sin² at
800 nm, the surface at 60 a.u. recorded at every step, 600 a.u. of field-free propagation, checkpointed every 200 output
samples (library 2.16.0); tSURFF on 2000 energies to 16 Up and 24 angles. Intensities 0.35, 0.5, 0.6, 0.7 and 0.8 × 4.25
× 10¹⁴ W/cm² (round 8's I_sat value). Partners: l_max × 1.5 at 0.5 and 0.7; the surface at 80 a.u. at 0.7. The surface
records stay on the cluster (`*_record.npz`).

**What it decides** (merge: `r10_2`).
* **The IC check of C3:** the plateau end (C3.1's break point of the comb-averaged spectrum along the polarization, in the
  window 0.5–1.4 times the classical end) within 6 % of 10.007 Up + 0.538 Ip at every intensity.
* **Convergence:** each partner changes the plateau end by at most 3 % and the plateau height (the yield at 4–8 Up along
  the polarization over the yield below 2 Up) by at most 20 %.
* Total yields at most 1. The SFA of the same pulses (Yukawa and Tong–Lin cores) is computed when the round is integrated.

## R10-3b. The growth of the depleted single-shot end in 3D (from R8-3)

**Why.** The C3 predictions rest on the orbit model, whose model term (6 %) is the growth of the depleted single-shot
end from 0.35 to 2.8 I_sat against the SFA; release 2.16.0 adds the SFA's c_e at the registered configurations (levels
4.96 and 4.29, 6.1 and 28 % below the orbit model on the same shots: argon far outside the term, hydrogen just beyond
it; the difference arises where shots of several I_sat set the ensemble end, beyond the 3D runs, while up to 2.8 I_sat
the two models' ends grow alike, below). The 3D ensemble of single-mode BSV needs energies of 40–60 Up of the saturation
intensity, beyond the partial waves the 3D runs can converge; four single shots test the growth itself in 3D.

**Runs.** Hydrogen on the uniform grid (dr 0.1, `auto_grid`, length gauge, numba threads on 8 cores) at 0.35, 0.7, 1.4
and 2.8 × 4.787 × 10¹⁴ W/cm², 8-cycle sin² at 800 nm, the surface at 20 a.u. recorded at every step and 300 a.u. of
field-free propagation, checkpointed every 100 output samples; tSURFF to 45 a.u. at 24 angles. Partners: l_max × 1.5 at
2.8 I_sat; the surface at 30 a.u. at 1.4 I_sat.

**What it decides** (merge: `r10_3b`). Each shot's end on its own backscattering plateau (2.5 decades below the median of
the comb-averaged axis spectrum over 5–8 Up, the first energy above 8 Up; the direct electrons of the 3D spectrum rise
above any scale-free reference). The growth from 0.35 to 2.8 I_sat against the orbit model's and the zero-range SFA's
at the same intensities and with the same measure (`reference/r10_3b_models.json`, computed before the runs: 5.58 for the
orbit model and 5.62 for the SFA, hydrogen with the exact rates and the PPT factor):
**within 6 % of the orbit model's** (the model term of the C3 predictions' budget); converged if each partner moves the
end by at most 3 %.

## R10-5. Tilted H2+ in full pulses (from R8-5)

**Why.** Round 8 followed the two-centre minimum with a single short trajectory (a gated burst of 1.25 cycles). Smoothed
over the interference fringes of that burst (about 2ω), its minimum lies at 1.33 ± 0.01 a.u. at every angle from 0 to 60
degrees; k R cos(θ) = π moves from 1.23 to 2.10 a.u. inside the plateau (0–40 degrees). Whether the gate or the tilted
dynamics holds the minimum in place is open. Full 8-cycle spectra, in which the minimum of aligned molecules is
established, decide it.

**Runs.** `tdse3d.molecular_tilted.tilted_molecule_run`: H2+ at R = 2, 780 nm, 2 × 10¹⁴ W/cm², 8-cycle sin² (the
library's pulse), l_max 50, m_max 10, dr 0.05, r_abs 45 + 25 a.u., dt 0.025, 200 samples per cycle, checkpointed every
400 samples, at 0, 10, 20, 30 and 40 degrees; partners m_max 14 at 30 and 40 degrees and l_max 60 at 40 degrees; the
same-Ip hydrogenic atom (`TDSE3D`, Coulomb sqrt(2 Ip)) in the same pulse, for the ratio.

**What it decides** (merge: `r10_5`). The minimum of the odd-harmonic intensity ratio (molecule along the field over the
atom, smoothed over three orders) between H15 and 0.95 of the cutoff order, against the bracket π²/(8 cos²θ)/ω: within
two orders at every angle where the bracket lies inside 0.9 of the cutoff; converged if each partner moves it by at most
two orders.

## R10-6. The noise-induced even harmonics of aligned H2+ (from R8-6; scores prediction 877f0f4a)

**Why.** Round 8's reference check failed: under its measure the eps = 0 run's even harmonics were up to 8 × 10⁻² of the
odd ones. On exact harmonic frequencies over the flat top the floor is at most 1.3 × 10⁻² (H30), and it cancels in the
2ω-induced difference to 10⁻⁵, but the rule stated before the runs excluded the scores. The 2ω-induced H30 ratio came
out about four times the registered 2.49 × 10⁻³. This round scores the prediction with the measure stated here.

**Runs.** `tdse3d.molecular.molecular_tdse_run`, H2+ at R = 2, 780 nm, 2 × 10¹⁴ W/cm², flat top with 2-cycle sin² ramps,
the field E0 env(t) [cos ωt + eps cos(2ωt + φ)], φ = 2πk/8, k = 0..7; checkpointed every 400 samples.
* 20 cycles: eps = 0 (one run), 0.005, 0.01 and 0.02 (eight phases each);
* 40 cycles: eps = 0 and 0.01 (eight phases);
* the numerics at 20 cycles: dt/2 and l_max 60, each at eps = 0 and at eps = 0.01 with phases 0 and 4.

**The measure (stated before the runs).** The dipole's DFT at the exact harmonic frequencies qω over the flat top (cycles
2 to N − 2) with a Hann window; the 2ω-induced amplitude D(eps, φ) − D(0) at the same numerics, its intensity q⁴|·|²
averaged over the eight phases; H30 divided by the geometric mean of H29 and H31 of the eps = 0 run, scaled to the
relative intensity 10⁻⁴ (divided by eps² and multiplied by 10⁻⁴): the registered quantity.

**What it decides** (merge: `r10_6`).
* **Linear response:** the scaled ratio at eps = 0.005, 0.01 and 0.02 within 10 %.
* **Window:** 40 against 20 cycles within 20 %. **Numerics:** dt/2 and l_max 60 within 20 % (phases 0 and 4).
* **The score:** the 40-cycle value (the 20-cycle one if the window check fails), with the largest of the window and
  numerics changes as its relative uncertainty, against 2.49 × 10⁻³ under the registered rule (pull, k = 2). Round 8's
  post-hoc value was about 1 × 10⁻².

## Stage B: what round 9 leaves open

Submitted after round 9 has been merged (`summary_round9.json`): `python make_tasks_round10.py --stage B --round9 DIR`
reads round 9's summary, task lists and results and writes `tasks/tasks_round10_stageB_B_<class>.txt` and
`tasks/stage_b_report.json`.
* **B1.** Every round-9 task without an output (timeouts, out of memory, node failures), rerun once by round 9's worker
  (copied into this bundle) with this round's library; R8-3b is not rerun (R10-3b replaces it).
* **B2.** R9-2: for an atom whose two replicas did not certify (level spread above one order, or a replica's end capped
  or undetermined), replicas 3 and 4 (seeds `[92, replica, 100 x, atom]`), 384 tasks per atom.
* **B3.** R8-7: if the 3D hydrogen level did not certify, replicas 5–8 (seeds `[87, replica, 100 x]`), 512 tasks.
* **B4.** R9-1: at each intensity whose convergence pair did not certify (0.1 order, 1 % in depletion), the finer pair
  l_max × 1.5 and dt/4 (`r10_b4`).
* **R9-6** (1600 nm argon): a pair that did not certify is reported; a finer pair exceeds the 72 h class.

The outputs of B1–B3 keep round 9's format: copy them into round 9's `results_round9/` (same paths) and rerun round 9's
merge; then run this round's merge with `--round9 DIR`.

## The bundle (`cluster_bundle_round10.zip`)

* `round10_workers.py`: one subcommand per family; each task writes one `.npz` atomically and skips itself when it exists;
  long runs keep a checkpoint (`<out>.ck.npz`) and resume from it.
* `make_tasks_round10.py`: stage A (priorities 1 and 2) and stage B; `tasks/task_costs_*.tsv`.
* `submit_round10.sh` (`PRIORITY=1|2|B`, optional `THROTTLE=N`), `slurm_round10_array.sh` (one core; the class
  `threaded` uses 8 cores and numba threads), `slurm_round10_merge.sh`.
* `merge_round10.py`: `summary_round10.json` with the checks above.
* `common/check_env_round10.py`: library ≥ 2.16.0, NumPy, numba, smoke runs of every family and of the merge.
* `round9_workers.py` (round 9's worker, for stage B), `reference/` (round 8's R8-1 plan, the round-8 re-analysis, the
  model references of R10-3b, round 9's reference data), the operator prompt, a report template, the library.
