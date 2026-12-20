# Phase B cluster tasks: TDCIS and RMT, the 3D kernel source, the UPPE against Luna.jl, Coulomb orbits against eTraj.jl and the full-Coulomb 3D TDSE, the attoclock, 3D response tables, hBN excitons and tilted H2+ (library 2.22.0; returned 2026-10-22)

Status: **returned 2026-10-22 and integrated in release 2.23.0** (item C0.1 of `docs/engine_roadmap_phase_c.md`).
Princeton Della, 18–22 October, from the bundle of library 2.22.0 with the engines of release 2.21.0
(`phaseB_claude_code_prompt.md`, the measures, checks and cells stated before the runs). 340 library tasks: 333 have
outputs; 7 failed at set-up on a library bug (below). The independent codes: RMT (git b8090be, with RMatrixII a0311f8),
Luna.jl v0.6.2 and eTraj.jl v1.0.0, built and run by the operator. 1520.6 core-h in all: the library's arrays 1182.2
against an estimate of 4540.6 (2181 of which were PB-1's strong-field runs, which could not run), the independent codes
333.4 (310.5 of them two 256-rank RMT calibrations that gave no step output). Of the merge's 127 checks 125 pass.

The report, the merge (and its previous version), the measured task costs and the raw extracts are in
`docs/data/phase_b_cluster` (`docs/phase_b_extract.py`, the deposit `cluster-phase-b-results`, which holds the compact
archive as returned); the merge of PB-1, PB-2, PB-3, PB-7 and PB-8 reproduces bit for bit from the returned outputs with
this release's library. Release 2.23.0 condenses the cells and checks (`docs/phase_b_analysis.py` →
`docs/data/phase_b_cluster/phase_b_cluster_derived.json`, packaged as `benchmarks/data/cluster_phase_b.json`), adds the
record `cluster_phase_b` (22 checks: 12 pass, 10 recorded failures) and the 18 cells with the merge's verdicts, and fixes
the two library bugs the runs found.

Release 2.24.0 scored C2 and C3 against RMT from the returned base runs (consistent; release 2.23.0 had quoted the
cross-sections of the 201.6 a.u. partner as the operator's, the base box is 403.2 a.u.), added the photoelectrons'
check against eTraj.jl with the library's orbits computed in the run (record `photoelectron_orbits_etraj`, an IC
check), made PB-6's norm tolerance and PB-7's depletion criterion opt-in decisions of the authors
(`docs/decisions.md`), and bundled what remains for the cluster as round 11 (`docs/cluster_round11.md`).

## Summary

| Cell | Family | Verdict | Key number | Criterion (stated before the runs) |
|---|---|---|---|---|
| `tdcis-xenon-giant-resonance-rmt` (C3) | PB-1 | consistent (release 2.24.0) | the merge's reader refused RMT's mid-step field (bug 2); the operator's cross-section of the base run (403.2 a.u.): 107.97 eV, FWHM 43.71 eV against TDCIS's 108.63 and 44.23; the 806.4 a.u. partner moves them by +0.21 and −0.03 eV | peak within 5 eV, FWHM within 10 eV, converged in the box (1 eV) |
| `tdcis-xenon-4d-rmt` (C2) | PB-1 | consistent (release 2.24.0) | as above: 105.34 eV, 40.63 eV against 105.56 and 41.13; the 806.4 a.u. partner −0.08 and −0.02 eV | as above |
| `tdcis-xenon-hhg-enhancement` | PB-1 | **pending** | no strong-field TDCIS run (bug 1) | the largest 5 eV bin ratio within a factor 3.16 of 10 (Pabst and Santra 2013) |
| `tdcis-xenon-hhg-rmt` | PB-1 | **pending** | no TDCIS partner (bug 1); strong-field RMT not run | 3 dB rms |
| `tdcis-argon-channels` | PB-2 | **pending** | the l_max partner at x = 0.5 failed (bug 1); from the base runs: the 3s share 6.0–8.3 × 10⁻⁴ with coupling (1 × 10⁻⁵ without), the plateau with over without coupling 0.88, 0.67, 0.82 | documented |
| `tdcis-argon-sae-plateau` | PB-2 | documented | TDCIS (3p) over the SAE on S2's grid (round 10's supplement, S8): 1.11, 0.85, 1.25 | documented |
| `atomic-kernel-3d-production` | PB-3 | consistent | photon numbers 0.88 dB rms from l_max 30 to 60, 0.13 dB from 60 to 90 | 1 dB rms |
| `uppe-luna` | PB-4 | **inconsistent** | the 1-bar, 10-cm argon cell consistent (dI 2.9 × 10⁻³ against 0.02); C10's cases dI 1.72–1.76 × 10⁻³ against 2 × 10⁻⁴ (energies within 9.4 × 10⁻⁶, spectra within 0.005 dB); Luna.jl's own rtol partner moves dI by 1.19 × 10⁻³ | per case (C10: I 2 × 10⁻⁴, U 2 × 10⁻⁵, S 0.2 dB) |
| `uppe-luna-envelope-limit` | PB-4 | **inconsistent** | Luna.jl's dI against the envelope driver 2.79, 2.25, 1.96 × 10⁻³ at 20, 40, 80 fs (ratio 0.81; the library's UPPE 0.53) | \|dI(40)/dI(20) − 1/2\| ≤ 0.15 |
| `uppe-rzt-gas-cell` | PB-4 | documented | the band H15–H25 of a 1-cm argon cell peaks at 0.15 bar with both drivers; UPPE over envelope from 0 dB (0.01 bar) to −0.63 dB (0.6 bar) | documented |
| `coulomb-orbits-3d-hydrogen-full-tail` | PB-5 | **inconsistent** | against the 3D TDSE with the tail kept to 100 a.u.: M1 0.18, asymmetry 0.094 (3D 0.089), Hellinger 0.230 | M1 ≤ 0.3, \|M3 − asym\| ≤ 0.1, M5 ≤ 0.2 |
| `coulomb-orbits-scts-3d-hydrogen` | PB-5 | **inconsistent** | the coherent SCTS map of 10⁹ orbits: M1 1.14, asymmetry 0.25, Hellinger 0.49 | as above |
| `coulomb-orbits-etraj` | PB-5 | consistent | the library's 3D CTMC and 2D SCTS against eTraj.jl with its start: the largest difference 0.99 of 3 standard errors | ≤ 1 (in units of 3σ) |
| `coulomb-orbits-argon-plateau` | PB-5 | consistent | classical over the converged 3D (S2) 1.22–2.48 (20°) at 2 % precision; with the tail screened 0.50–0.95 | within a factor 3 |
| `attoclock-hydrogen` | PB-6 | documented | the attoclock angle 5.9–16.9°, TDSE minus orbits −3.8 to +8.6°, the backpropagated delay −24 to +105 as at 1.0–2.5 × 10¹⁴ W/cm² | documented |
| `response-table-3d` | PB-7 | **inconsistent** | the held-out 95 % quantile 0.76 (it would pass), but 12 node files deplete hydrogen by 0.71–0.80 against the stated 0.7 | the quantile ≤ 1 and every check passes |
| `qrs-molecular-3d-h2plus-tilted` | PB-8 | **inconsistent** | the shift of the two-centre minimum with the angle, 3D minus QRS: ≤ 0.06 a.u. at 10°, 0.87 a.u. at 40° | 0.2 a.u. |
| `excitonic-hbn-harmonics` | PB-8 | documented | the excitonic over the plain SBE above the gap +3.73, +0.90, −0.38 dB at ε = 1, 2, 4 (1.16 TW/cm²); the 1s binding 1.43 eV free-standing | documented |

A pending cell is carried by the recorded failure that names what has not run (`pb1_rmt_cells_scored`,
`pb1_strong_field_tdcis_ran`, `pb2_channels_complete`). The cluster-scale `coulomb-orbits-argon-plateau` replaces the
local cell of release 2.21.0 (which compared fewer orbits with round 8's 3D grids).

## The two library bugs, fixed in release 2.23.0

1. **The Poisson kernel of the Hartree–Fock core overflowed at high multipoles.** `manybody.hartree_fock.RadialPoisson`
   formed the boundary term with R^(2k+1) as a float, which leaves the double range at k ≥ 58 on PB-1's 250 bohr box
   (`OverflowError`); the exchange of l_max 120 with the 4d shell needs k up to 122. All six strong-field TDCIS runs of
   PB-1 and PB-2's l_max partner stopped at set-up. The kernel now forms the term from (r/R)^k where R^(2k+1) leaves the
   double range: bit for bit as before below that, equal to the extended-precision term to 10⁻¹² above it (the live
   check `cluster_phase_b/hartree_fock_kernel_finite_at_high_multipoles`), and PB-1's set-up at l_max 120 completes.
2. **The RMT reader refused RMT's mid-step field.** `external_outputs.rmt_absorption_cross_section` required the field
   on the dipole's samples; RMT writes the field at t + Δt/2 (its `io_files.f90`). The reader now accepts field times
   that are the dipole's shifted by one constant offset of at most one output interval and takes each Fourier transform
   on its own samples (`manybody.tdcis.absorption_cross_section(t_field=...)`; without it the transforms of release
   2.22.0 bit for bit); any other layout is refused (the live check `cluster_phase_b/rmt_reader_accepts_the_mid_step_field`).
   RMT's own test run from the operator's build (`tests/data/rmt_mid_step`: the field 0.005 a.u. after the dipole's
   samples), which the reader of 2.22.0 refuses, now reads. The six weak-pulse runs stay on the cluster, so C2 and C3 are
   scored when the merge reads them with this reader.

## By family

**PB-1 (xenon TDCIS and RMT).** The weak-pulse route reproduces the shipped linear-response curves (the peak within
0.004 and 0.06 eV, the FWHM within 0.12 eV). The RMT runs (L_max 1, outer box 403.2 a.u., Δt 0.01, with box partners
at 201.6 and 806.4 a.u.) are complete; the operator's cross-sections, with the field interpolated to the dipole's
times, fall inside C2's and C3's tolerances (above). Doubling the box moves the peak by at most 0.21 eV (three
targets) and 0.08 eV (4d only); halving it moves the 4d peak by 1.2 eV. The strong-field TDCIS runs at 1.69 and 1.8 µm stopped at set-up (bug 1), so the enhancement
cell and its RMT partner wait; two 256-rank calibrations of RMT's strong-field runs gave no step output in 10 and 62
minutes and were not diagnosed.

**PB-2 (argon channel-resolved TDCIS at 800 nm).** The seven runs pass their checks (norm, tSURFF yield, Krylov bound);
the post-pulse partner moves the measure by 0.006. Interchannel coupling raises the 3s share of the photoelectrons by
about 70 times (to 6.0–8.3 × 10⁻⁴) and lowers the plateau of the summed channels to 0.67–0.88 of the intrachannel one;
the 3p plateau of TDCIS lies within 25 % of the SAE's on S2's grid (0.66–0.85 with PA-3's SAE on Phase A's grid).

**PB-3 (the 3D kernel source in production).** Hydrogen at 800 nm and 10¹⁴ W/cm², two and eight cycles, the accumulator
route with a source time at every step: the photon numbers converge in l_max (above); the coherent part equals the
solver's emission to 7.2 × 10⁻¹⁶ and every photon number is positive.

**PB-4 (the UPPE against Luna.jl, and the gas cell).** The energy theorem, the rate table, Luna.jl's layout and the
(r, z, t) steps pass. The library's UPPE and Luna.jl agree on the 1-bar, 10-cm argon cell; on C10's cases they differ by
1.7 × 10⁻³ in the on-axis peak intensity, about nine times the library's partner spread but of the size of Luna.jl's own
change from rtol 10⁻⁷ to 10⁻⁸ (1.19 × 10⁻³ at 40 fs); Luna.jl's dI against the envelope driver falls only by 0.81 from
20 to 40 fs, so its floor at rtol 10⁻⁷ masks the first-order envelope limit that the library's UPPE shows (0.53). A run of
Luna.jl at a tighter rtol decides both cells.

**PB-5 (Coulomb orbits at cluster scale).** The 3D TDSE with the Coulomb tail kept to 100 a.u. (iSURF on irECS, velocity
gauge, l_max 100) is converged (the l_max 150 and Δt/2 partners move M1 by 2 × 10⁻⁴ and M5 by 6 × 10⁻⁴); against it the
shipped quantum orbits meet the envelope and the asymmetry but not the Hellinger distance (0.230 against 0.2): the full
tail narrows round 8's gap (0.26) without closing it. The coherent SCTS map is far from it. Against eTraj.jl, with
eTraj.jl's ADK start, the library's 3D CTMC and 2D SCTS orbits agree within three standard errors on all four measures;
with the library's own start they differ (z up to 20), which is the start distribution, not the propagation. Argon's
classical plateau reaches 2 % precision and lies within the factor 3 of the converged 3D (S2).

**PB-6 (the attoclock of hydrogen).** Two-cycle circular 800 nm pulses at 1.0–2.5 × 10¹⁴ W/cm²: the l_max partners move
the angle by 2 × 10⁻¹³ degrees and the delay by 2.5 × 10⁻⁹ as, the segmented runs reproduce one run to 8 × 10⁻¹⁵, and
the highest partial waves hold at most 10⁻²⁴ of the norm. The final norm is 1 + 1.1–1.4 × 10⁻¹² against the stop check's
10⁻¹² (accumulated round-off of long four-thread propagations; recorded). No comparison with Sainadh et al. (2019) is
made: their 6 fs, 770 nm, ellipticity 0.84 pulses were not run.

**PB-7 (3D response tables).** The table of the 12 even intensity nodes predicts the 11 odd ones within its own error
estimate (95 % quantile 0.76 over 1886 points, the largest 1.93); the l_max and Δt partners move the table by 0.056 and
0.023 dB. Against the SFA table, 8.1 dB and 1.03 rad rms (documented). 12 node files at 3.55–4.0 × 10¹⁴ W/cm² deplete
hydrogen by 0.71–0.80, above the 0.7 stated for "below saturation" (4.8 × 10¹⁴ for this pulse), so the cell is
inconsistent by its rule: a choice of the grid or of the criterion, which a rerun cannot change.

**PB-8 (hBN excitons and tilted H2+).** hBN: 30 runs; the k400 and Δt/2 partners within 0.07 dB above the gap; the
Wannier 1s binding 1.43, 0.81 and 0.38 eV at ε = 1, 2, 4 (Molinero et al. quote about 2.0 eV free-standing; their figures
were not read, so no number of theirs is compared). Tilted H2+: 13 points at R = 1.6–2.4 bohr and 10–40°; the m14 and l60
partners change nothing; the QRS shift follows the 3D TDSE's at 10° and drifts with the angle, so the plane-wave dipole
misses the two-centre continuum of tilted molecules.

## What remains

| Item | Why | Next |
|---|---|---|
| C2 and C3 against RMT | the reader of 2.22.0 refused the mid-step field (fixed) | scored in release 2.24.0 from the base runs' cross-sections (consistent) |
| The strong-field TDCIS of xenon (6 runs) and PB-2's l_max partner | the Hartree–Fock kernel overflow (fixed) | cluster round 11 (R11-1), with the diagnosis of RMT's 256-rank start (R11-2) |
| C10 against Luna.jl | Luna.jl's tolerance partner is of the size of the gap | Luna.jl at rtol 10⁻⁸, 10⁻⁹ and 10⁻¹⁰ on the three C10 cases (round 11, R11-3) |
| PB-6's norm check | round-off of long propagations beyond 10⁻¹² | the authors' decision `norm_tolerance` (release 2.24.0: a tolerance that scales with the step count passes, as an opt-in option) |
| PB-7's depletion criterion | the grid reaches 0.8 depletion below the stated I_sat | the authors' decision `table_depletion` (release 2.24.0: the trimmed grid and the I_sat criterion pass, as opt-in options) |
| C6 (hydrogen's map) | the Hellinger distance 0.23 with the full tail | Phase C, C0.3 (release 2.24.0): the uniform sum at folds leaves it at 0.230; SCTS-QI and the quantum-light weights are next |
| The surface records | kept on the cluster (933 MB) until the integration is confirmed | the authors' confirmation |

## Returned files

The compact archive `ultrafastQ_phaseB_results.zip` (25.2 MB): the report, `summary_phase_b.json` and its previous
version, the measured task costs and core-hours, the task lists with their originals, the logs of the failed tasks, the
drivers, inputs and logs of the independent codes (text only), the small results of every family and the metadata of the
held RMT runs. The full tarball, the RMT binaries and time series, Luna.jl's `output.h5` files and the surface records
stay on the cluster.
