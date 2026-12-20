# Phase C on the cluster: the independent codes of gate G3 and the cluster-scale runs of Phase C's engines (library 2.25.0; returned 2026-11-03)

Status: **returned 2026-11-03 and integrated in release 2.27.0.** Princeton Della, library 2.25.0: 573 task lines of
the nine families (572 complete; the 4 PC-9 lines of the a1 stretch ran again with the right mode), the builds of tRecX
(fd6da40, from its public mirror), Octopus 15.1 and SALMON 2.2.2, and their six TDDFT lines; 414 core-h by `sacct`
(593 jobs), 317 of them PC-4's TD-CASSCF. The report, the merge (`summary_phase_c.json`), the measured task costs, the
jobs, the operator's commands and the raw extracts are in `docs/data/phase_c_cluster` (`docs/phase_c_extract.py`, the
deposit `cluster-phase-c-results`). Release 2.27.0 re-analyses every family (`docs/phase_c_analysis.py` →
`docs/data/phase_c_cluster/phase_c_cluster_derived.json`, packaged as `benchmarks/data/cluster_phase_c.json`): the
re-analysis reproduces the merge (the verdicts, and the values within 7 × 10⁻⁷) and measures the pumped laser's spectral
widths by the interpolated half maximum, where the merge counted grid points 0.63 core-hole widths apart. The record
`cluster_phase_c` (37 checks, 14 recorded failures) and three cells come from it. Gate G3 is not closed: neither
independent code of C16 and C17 returned a run.

## Results (returned 2026-11-03)

**PC-1 (C16: the molecular channels against tRecX's haCC).** tRecX was built and its haCC inputs written (He at l_max
20 and 25, N2 and CO at 16 and 20, the library's pulse exactly), but haCC's ionic and neutral states come from COLUMBUS
data that are not public for these systems, and the developers' host, where they are requested, is unreachable from
the cluster (`DATA_REQUEST.md`): C16 stays pending (`pc1_c16_against_trecx`, recorded). The library's eight runs
completed: N2 and CO converge in l_max (from 16 to 20 the yield moves by 0.47 % and 1.26 %, H3-H9 by 0.004 and 0.034
dB), helium at the plan's l_max 4 and 8 does not (42 % and 5.5 dB; `pc1_he_converged_in_l_max`, recorded). The
single-centre Hartree-Fock energies stay 0.69 (N2) and 0.80 hartree (CO) above PySCF's at l_max 12-20: converged in
l_max, not to the reference. The operator's pulse check found that tRecX writes its field to `Laser`, not `expec`, as
+dA/dt, the opposite sign of the library's E = -dA/dt: the bundle's check of the fields would have failed by a factor
2. Release 2.27.0 reads it (`external_outputs.trecx_laser_field`), and on tRecX's own pulse check it recovers the
library's pulse within 3.8 × 10⁻⁷ (`pc1_trecx_field_read_back`, an XR check).

**PC-2 (C17: TDDFT against TDCIS and the 3D SAE).** None of the six TDDFT lines ran. Octopus 15.1 stops on the
obsolete `Units = atomic`; SALMON 2.2.2 on a box of 2 × 20 bohr that is no whole number of 0.3-bohr steps, and the
runner set its `nelec` to Z (10 and 18) for pseudopotentials of eight valence electrons. The authors decided to report,
not repair, on the cluster (2026-10-26); release 2.27.0 corrects the three in `benchmarks.independent.runners` (Octopus
without `Units`; SALMON's box 134 × 0.3 bohr; `nelec` the pseudopotential's `zion`, read from its file): C17 stays
pending (`pc2_c17_tddft_lines_ran`, recorded). The library's side ran: TDCIS and the 3D SAE differ by 1.2 dB (neon) and
6.9 dB (argon) rms at 27-82 eV, the SAE placing argon's Cooper minimum near 40 eV; TDCIS's two forms differ by 1.3 and
2.7 dB.

**PC-3 (the nondipole share, C0.2).** All four checks stated before the runs hold: the momentum balance within 0.65 %
at l_max 80 (1 %), l_max 60 to 80 within 0.001 and 0.013 at 10¹⁴ and 2 × 10¹⁴ W/cm² (0.02), |m| ≤ 2 within 0.0003
(0.01). The photoelectron's share of I_p/c beyond its kinetic share, from the atom's momentum and extrapolated in 1/t,
is 0.032 at 800 nm and 10¹⁴ W/cm² against the nondipole SFA's 0.224. At 800 nm it rises with the intensity, -0.05,
0.03, 0.09 and 0.12 at 0.5, 1, 1.5 and 2 × 10¹⁴ W/cm²; at 1600 nm and 0.5 × 10¹⁴ it is 0.15. The SFA gives 0.22-0.23
throughout, Chelkowski et al. 0.3 and Klaiber et al. 1/3. `nondipole-3d-longitudinal` stays documented, now converged.

**PC-4 (TD-CASSCF of helium in haCC's pulse).** The energies fall variationally along the ladder, -2.86168, -2.87800
and -2.89767 hartree for CAS(2,1), (2,2) and (2,5), 6.1 mhartree above the exact -2.90372. At ten ETD4 steps per 0.5
a.u. the norm rises above 1 with the absorber, by 1.9 × 10⁻⁵ (CAS(2,2)) and 7.3 × 10⁻⁵ (CAS(2,5); 1.7 × 10⁻⁶ at twenty
steps), so 1 - norm is no ionization yield (CAS(2,5): -7.3 × 10⁻⁵): `pc4_norm_at_most_1_plus_1e-5`, recorded. The
dipole is converged in the step (5.3 × 10⁻⁵; 1e-3 stated). CAS(2,9) ran out of time twice on one core (72 h, then the
cluster's 6-day limit) and the worker had no checkpoint, so the ladder is not scored (`pc4_ladder_converged_1db`,
recorded); CAS(2,2) lies 8.3 dB and CAS(2,1) 3.0 dB from CAS(2,5) at H3-H13.
Release 2.27.0 finds the cause and closes the balance (`manybody.tdcasscf`). The ETD4 step's local error in the orbitals' overlap, largest in the weakly occupied natural orbitals and present without field or absorber, is turned into norm by the Löwdin step that keeps Psi. `propagate` now scales C after every step to the norm before it minus the norm the absorber removed (a Runge-Kutta quadrature of the absorption rate, never negative): the norm never rises and 1 - norm is the absorbed norm, converged in the step (CAS(2,5) on a smaller grid in the round's pulse: 4.1775 and 4.1770 × 10⁻⁶ at five and ten steps), while the dipole moves within the step's error; `norm_balance=False` is release 2.25.0's propagation. The orthonormality defect compared orbitals of different m (the round's `defect` of about 1 for CAS with m = ±1 meant nothing); it is corrected, and a run resumes from its checkpoints to the last bit (`checkpoint`, `restart`).

**PC-5 (emulators on the 3D TDSE, K9).** Against the direct quadrature of 384 runs (24 Gauss-Hermite × 16 CEP nodes),
the polynomial chaos of the 64-node design meets the ionization and the H15-H25 yield within 0.50 and 0.16 standard
deviations, and the Gaussian process the ionization within 0.64, but it misses the H15-H25 yield by 2.2 % at an error
estimate of 1.0 % (2.14 standard deviations; `pc5_emulated_within_2sigma_64`, recorded). The 16- and 32-node designs
and co-kriging of the 16 3D runs on 24 ADK yields lie within two standard deviations.

**PC-6 (time-bin chains, P10).** Two-site TDVP of the pulsed OPA on 16, 32 and 64 bins: the total signal photons agree
between bond dimensions 32 and 64 within 3.8 × 10⁻⁹ (1e-3 stated), 0.1515 photons per bin at every chain length.

**PC-7 (stochastic Maxwell-Bloch, P11).** Against the exact cascaded master equation of 4-7 emitters the Hermitian
noise overestimates the photons by 5.2-7.5 % (|z| up to 188 with 256,000 trajectories), the phenomenological noise by
60-71 %, where one emitter agreed within one standard error in release 2.25.0 (`pc7_hermitian_within_4sigma`,
recorded). The gain scan of C12's medium goes from the linear regime (coupling × 1: flux 0.99 of the closure, depletion
0.002) into depletion (× 4: 0.29; × 16: 0.75); at × 64 release 2.25.0's integrator gave NaN from its first step in
both noises (`pc7_gain_scan_finite`, recorded). Release 2.27.0's `maxwell_bloch.simulate` takes the steps the explicit Heun step needs to stay stable (the emitters' Rabi rotation in their own burst, up to gamma n per unit time, at most 2 radians per step; `substeps` is a minimum): × 64 now runs with 29 steps per interval (depletion 0.93), finite but not converged (its flux 8 % below a run with 116), while every run that met the bound is unchanged bit for bit. In the pumped inner-shell laser (100 slices, the 1s shell
photoionized by a pump of FWHM 2 core-hole lifetimes) the averaged spectrum widens with the small-signal gain: 1.8,
2.1, 2.5 and 2.9 core-hole widths at gains 5, 10, 20 and 40 (Hermitian noise; the phenomenological 1.9-3.2), while the
output shortens from 2.5 to 1.4. Of the three predictions stated before the runs, gain narrowing below the natural line
fails in both noises (recorded), saturation broadening holds in both and the output is shorter than the pump in both.
The merge's grid count of the widths (a grid of 0.63) gave the phenomenological broadening as false.

**PC-8 (Ruberti et al.'s Bell test by RMT).** Not run: RMT's semi-relativistic inner region needs R-matrix I, whose
distribution needs a password from its authors (no public mirror; RMatrixII couples in LS only). The pulse's
`EField.inp` was written (`pc8_rmt_runs_returned`, recorded).

**PC-9 (SiH4's B-C coherence).** The RHF/aug-cc-pVDZ Hessian has no imaginary frequency, and its single a1 stretch
(2341.3 cm⁻¹) lies above the t2 stretch (2333.2 cm⁻¹ × 3), at index 8: the bundle's task list took index 5, a
t2-stretch component, and the four lines ran again with index 8 (the authors' decision of 2026-10-29). Release 2.27.0
names the modes by symmetry (`manybody.nuclear_motion.xy4_modes`). EOM-CCSD gives the B-C beat at the equilibrium as
1.310 fs in aug-cc-pVDZ and 1.458 fs in aug-cc-pVTZ, outside the measured 1.31-1.39 fs in both
(`pc9_beat_in_the_measured_bracket`, recorded) but bracketing it: the Rydberg-like C state is not converged in the
basis. The multimode harmonic model of B and C (one component of each of the four modes) beats at 1.347 fs, inside the
bracket, but decoheres in 21.3 fs, not within 15 fs, and does not revive within 80 fs (40-55 fs measured): both
predictions fail (recorded).

## What remains (after release 2.28.0)

- C16: haCC's COLUMBUS data for He, N2 and CO from the tRecX developers (the request is the operator's
  `DATA_REQUEST.md`), then tRecX's runs; on the library's side helium at l_max 12 and 16, and the single-centre
  Hartree-Fock gap of N2 and CO (0.69 and 0.80 hartree at l_max 12-20). Blocked: the route is marked unavailable
  (`docs/capabilities.md`).
- C17: the six TDDFT lines again with the runners of release 2.27.0 (Octopus 15.1, SALMON 2.2.2 with the PseudoDojo
  pseudopotentials): the final cluster round.
- PC-4: CAS(2,9) with checkpoints (release 2.27.0) across jobs of the six-day limit, and then the ladder against
  CAS(2,5); the norm balance on the round's case: the final cluster round.
- PC-5: done in 2.28.0: the Gaussian process of the logarithm (`uq.GaussianProcess(transform="log")`, leave-one-out
  calibration, the lognormal quadrature) meets the direct quadrature within 1.10 standard deviations for all three
  designs and both observables (`pc5_log_gp_within_2sigma_all`); the linear process's 2.2 % miss is its bias.
- PC-7: done in 2.28.0: the excess for cascades of emitters is a property of the stochastic equations, not of the step
  (`maxwell_bloch_cascade_domain`), and the gain scan's x 64 converges in the step on common noise paths (0.15 % from
  232 to 464 steps per interval: `strong_coupling_converges_in_the_step`).
- PC-8: R-matrix I (its authors' password) or another relativistic R-matrix inner region for argon: blocked; the Bell
  test runs on the library's circular-field TDCIS (`manybody.tdcis_vector`), converged in l_max in the final round.
- PC-9: the C state in a larger basis (aug-cc-pVQZ or Rydberg functions). The vibronic coupling beyond harmonic
  surfaces is done in 2.28.0 for B and C (`manybody.vibronic`, record `vibronic_sih4`: they share their Jahn-Teller
  couplings through the 2t2 hole, and the a1 stretch alone decoheres them, at 40 fs); the paper's 15 states (the dark
  state A that B's population reaches within 7 fs) are not computed, and the eight degenerate modes together are a task
  of the final cluster round.

## The plan as bundled

Release 2.25.0 implemented Phase C of the engine roadmap (`docs/engine_roadmap_phase_c.md`): the field object (K8),
the emulators (K9), the retrieval kernel (K12), the supermodes of the Gaussian interaction frame with TDVP (P10),
stochastic Maxwell-Bloch (P11), TD-CASSCF, the molecular channels, the nuclear-motion layer and the TDDFT adapters
(P12), the nondipole 3D TDSE (C0.2), SCTS-QI and the quantum-light weights (C0.3) and the smaller items (C0.5). Gate G3
was scored where the library alone can score it: C8, C9, C12 and C15 are consistent. What remains needs the cluster:
the two cells against independent codes (C16 against tRecX's haCC, C17 against Octopus and SALMON), and the
production runs whose local versions are too small to decide (the nondipole share at 800 nm, the TD-CASSCF ladder in a
strong field, the emulators on the 3D TDSE, long time-bin chains, Maxwell-Bloch beyond the linear regime, the Bell test
of Ruberti et al. with a circularly polarized field, the excited-state surfaces of SiH4). This page is the plan of that
round: nine families, their runs, and the checks their merge applies, stated before the runs.

The bundle is `cluster_bundle_phase_c` (the workers `phase_c_workers.py`, the task lists of `make_tasks_phase_c.py`,
the merge `merge_phase_c.py`, the environment check `common/check_env_phase_c.py`) with its operator prompt
`CLAUDE_CODE_CLUSTER_PROMPT_PHASE_C.md`; the library is release 2.25.0 (`ultrafastq_v2_174.tar.xz`).

| Family | Cell or item | What | Priority | Tasks | Core-h (estimate) |
|---|---|---|---|---|---|
| PC-1 | C16 | He, N2 and CO in haCC's 400-nm pulse: tRecX's haCC (the operator) and the library's molecular channels (l_max 4-20) | 1 | 8 + tRecX runs | ~143 + tRecX |
| PC-2 | C17 | neon and argon: Octopus and SALMON (kick; Octopus also the library's pulse) and the library's TDCIS and 3D SAE | 1 | 4 + 6 TDDFT runs | ~18 + TDDFT |
| PC-3 | C0.2, `nondipole-3d-longitudinal` | hydrogen's photon-momentum share at 800 and 1600 nm, l_max 40-100, boxes that keep the photoelectrons | 1 | 9 | ~42 |
| PC-4 | P12 part 1 | helium in haCC's pulse by TD-CASSCF: CAS(2,1), (2,2), (2,5), (2,9) and the step's partner | 2 | 5 | ~96 |
| PC-5 | K9 | emulators trained on the 3D TDSE: CEP and intensity averages of hydrogen's ionization and harmonics | 2 | 496 | ~64 |
| PC-6 | P10 | the pulsed OPA on 16-64 time bins by TDVP at bond dimensions 16-64 | 2 | 9 | ~33 |
| PC-7 | P11 | Maxwell-Bloch: 4-7 emitters against the exact cascade, the gain scan, the pumped regime of X-ray lasing | 2 | 24 | ~21 |
| PC-8 | `ruberti2024` | argon in Ruberti et al.'s circularly polarized pulse by RMT (where feasible) | 3 | RMT runs | <= 2,000 |
| PC-9 | `nuclear_motion_sih4` | SiH4's EOM-CCSD singlets along four normal modes; the B-C coherence's decoherence | 1 | 1 + 18 | ~16 |

## PC-1: the molecular channels against tRecX's haCC (cell C16)

**Why.** C16 compares the library's channels (Koopmans holes of a single-centre Hartree-Fock, the electron on the same
FE-DVR grid: `manybody.molecular_channels`) with haCC, the hybrid anti-symmetrized coupled channels of tRecX
(Majety, Zielinski and Scrinzi 2015; Chundayil, Majety and Scrinzi, Comput. Phys. Commun. 303, 109279 (2024)), which
shows He, N2 and CO in 400-nm pulses. haCC's ionic and neutral states come from a customized COLUMBUS; tRecX ships
tutorial inputs, and the COLUMBUS data of selected systems are public, the others on request (the paper's statement
of availability).

**Runs.** tRecX (the operator builds it at a recorded commit and runs its haCC inputs for He, N2 and CO; the prompt,
Section 4.1): helium in 2 × 10¹⁴ W/cm² and N2 and CO in 10¹⁴ W/cm² at 400 nm with a cos² pulse, the molecular axis
along the polarization; the dipole (length form), the field and the photoelectron spectrum written; `run_meta.json`
names the columns. The library (`pc1_channels`): the same systems with the cos² vector potential of 16.5 cycles (its
intensity FWHM is 6 cycles), helium at l_max 4 and 8 (one 1s hole), N2 and CO at l_max 12, 16 and 20 (the HOMO σ, the
π pair and the next σ as holes; PySCF's cc-pVTZ 1s cores frozen), r_max 60 a.u. with the absorber 10⁻³ (r − 40)²,
virtual orbitals below 8 hartree. If tRecX's pulse differs, the library's tasks run again with `--field_file`, tRecX's
field as two columns.

**What it decides.** `check_fields_agree`: the field of every tRecX run within 1 % (largest deviation over the largest
field) of the library's; otherwise the comparison waits for the rerun with tRecX's field. Helium (the cell's
criterion): `check_he_yield_within_10pct` (the ionization, 1 − norm at the end, within 10 % of tRecX's) and
`check_he_hhg_within_3db` (the harmonic spectra, length form, at H3-H13 within 3 dB rms): C16 is consistent when both
hold. N2 and CO are documented: their yields and H3-H9 against tRecX's, and the library's convergence from l_max 16 to
20. The library's single-centre expansion converges slowly for off-centre nuclei (N2's Hartree-Fock energy lay 0.90
and 0.54 hartree above PySCF's at l_max 8 and 12 in release 2.25.0), the cost haCC's Gaussian shells avoid.

## PC-2: TDDFT against TDCIS and the 3D SAE (cell C17, documented)

**Runs.** Octopus and SALMON, built by the operator (Octopus 14 or later, SALMON 2.2), with the inputs of
`benchmarks.independent.runners` (an atom in a sphere of 20 bohr, spacing 0.3 bohr, LDA (Perdew-Zunger)): neon and
argon with a kick of 0.005 a.u. (1,000 a.u.), and with Octopus the library's pulse (0.0534 a.u., 800 nm, four cycles,
sin² envelope; the sphere 40 bohr). SALMON needs norm-conserving pseudopotentials (the prompt names them). The library
(`pc2_library`): TDCIS with the valence holes and full coupling (the kick's cross-sections in both forms; the pulse's
dipole at l_max 30) and the 3D SAE of the Tong-Lin potential (its valence cross-section from `tdse3d.continuum`; the
pulse's dipole from `media.tdse3d.TDSEAtom3D`).

**What it decides.** `check_codes_agree_within_10pct`: Octopus and SALMON (the same functional) within 10 % rms in the
cross-section at 27-82 eV (1-3 hartree), the independent codes against each other. C17 is documented: the TDDFT
cross-sections against TDCIS's and the SAE's (rms dB at 27-82 eV), and the pulse's harmonics (H3-H21) of Octopus,
TDCIS and the SAE (the exchange-correlation difference).

## PC-3: the nondipole share at the cluster's scale (C0.2)

**Why.** In release 2.25.0 the photon-momentum identity of the nondipole 3D TDSE holds at 400 nm (both terms within
0.6 % at l_max 20). At 800 nm and 10¹⁴ W/cm² the momentum balance ⟨p_x⟩_free + P_atom = W/c at the end of a
four-cycle pulse misses by −46 % and −2.5 % at l_max 30 and 40 on a box of 600 a.u. that keeps every photoelectron
(on a box of 220 a.u., whose absorber takes the fastest electrons before the pulse ends, by −9.4 % and −7.4 % at l_max
40 and 60): the quadrupole term couples the high partial waves the quiver motion reaches. The photoelectron's share
of I_p/c from the atom's momentum, which does not see the absorber, is 0.044 and 0.032 at l_max 40 and 60 (extrapolated in
1/t); every estimate at l_max ≥ 40 lies between 0.025 and 0.063, below the nondipole SFA's 0.223,
but none has converged in l_max.

**Runs** (`pc3_nondipole`): hydrogen, four-cycle sin² pulses, the first-order nondipole terms, boxes of 1,000 a.u.
(1,500 at 1600 nm) with the absorber in the last 30 a.u., 450 a.u. after the pulse with r(t) every 25 a.u.: 800 nm at
10¹⁴ W/cm² with l_max 40, 60, 80 and at l_max 60 with |m| ≤ 2; 0.5, 1.5 and 2 × 10¹⁴ at l_max 60 (2 × 10¹⁴ also at 80);
1600 nm at 0.5 × 10¹⁴ with l_max 100.

**What it decides.** `check_momentum_balance_1pct`: the balance ⟨p_x⟩_free + P_atom = W/c within 1 % at l_max 80
(10¹⁴ W/cm², the photoelectrons on the grid); `check_l_max_converged_1e+14` and `_2e+14`: the extrapolated share at
l_max 60 and 80 within 0.02; `check_m_max_converged`: |m| ≤ 2 against |m| ≤ 1 within 0.01. Then the cell
`nondipole-3d-longitudinal` is re-scored, documented: the converged share against the nondipole SFA's of the same
pulses (0.223 at 800 nm and 10¹⁴ W/cm² in release 2.25.0), Chelkowski et al.'s 0.3 and Klaiber et al.'s 1/3.

## PC-4: TD-CASSCF of helium in a strong field (P12 part 1)

**Runs** (`pc4_casscf`): helium in haCC's 400-nm pulse at 2 × 10¹⁴ W/cm² (PC-1's), CAS(2,1) (TDHF), CAS(2,2), CAS(2,5)
and CAS(2,9) (the ladder of release 2.25.0's C15 study) at l_max 12 on the 80-a.u. Hartree-Fock grid with the absorber
10⁻³ (r − 55)², ten ETD4 steps per 0.5 a.u., and CAS(2,5) with twenty.

**What it decides.** `check_norm_at_most_1_plus_1e-5` (the norm never above 1 + 10⁻⁵: the smoke runs of CAS(2,5)
reached 1 + 2 × 10⁻⁶ with the absorber), `check_step_converged_1e-3` (the dipole of CAS(2,5) at twenty steps within
10⁻³ of its largest value at ten), `check_ladder_converged_1db` (CAS(2,5) against CAS(2,9) within 1 dB rms at H3-H13);
documented: the ladder against tRecX's haCC helium (PC-1).

## PC-5: emulators trained on the 3D TDSE (K9)

**Runs** (`pc5_tdse3d`): hydrogen, a two-cycle 800-nm sin² pulse, the peak intensity lognormal (10 %) about 10¹⁴ W/cm²
and the CEP uniform, on the grid rule of its band: Latin hypercube designs of 16, 32 and 64 nodes and the direct
quadrature of 24 Gauss-Hermite × 16 CEP nodes (384 runs); the ionization and the yield of H15-H25.

**What it decides.** `check_emulated_within_2sigma_64`: the Gaussian-process and polynomial-chaos averages of the
64-node design within two of their standard deviations of the direct quadrature, for both observables (K9's criterion
of release 2.25.0 on the 1D TDSE and ADK); documented: the 16- and 32-node designs and co-kriging of the 16 3D runs on
24 ADK yields.

## PC-6: long time-bin chains (P10)

**Runs** (`pc6_tdvp`): the pulsed degenerate OPA of `qhhg.supermodes.time_bin_opa` (a Gaussian pump profile of peak
amplitude 1.2 over the bins, walk-off hopping 0.4 and 0.25, Fock cutoffs 4 and 4) on 16, 32 and 64 bins at bond
dimensions 16, 32 and 64, two-site TDVP to t = 0.6.

**What it decides.** `check_bond_converged_1e-3`: the total signal photons on 64 bins within 10⁻³ between bond
dimensions 32 and 64; documented: the discarded weights and the photons per bin.

## PC-7: Maxwell-Bloch at scale (P11)

**Runs** (`pc7_mb`), both noise variants: the cascade of 4, 5, 6 and 7 emitters (256,000 trajectories) against the
exact cascaded master equation; C12's medium with the coupling 1, 4, 16 and 64 times C12's (64,000 trajectories), from
the linear regime into depletion; an inner-shell lasing medium in the units of the core-hole decay (100 slices, no
initial inversion, the 1s shell photoionized by a pump of FWHM 2 peaking at τ = 3, small-signal gains 5, 10, 20, 40;
16,000 trajectories with the output fields), after the K-alpha lasing of Cu and Mn (Linker et al., Nature 642, 934
(2025), where sub-femtosecond Rabi cycling broadens the spectrum).

**What it decides.** `check_hermitian_within_4sigma`: the Hermitian variant's output flux within four standard errors
of the exact cascade at every delay for 4-7 emitters (one emitter: within one in release 2.25.0). Documented, with
three predictions stated now: the averaged spectrum at gain 10 narrower than the natural line (gain narrowing), at gain
40 broader than at gain 20 (Rabi broadening at saturation), and the output at gain 40 shorter than the pump.

## PC-8: Ruberti et al.'s Bell test with RMT (where feasible)

**Why.** Ruberti, Averbukh and Mintert (Phys. Rev. X 14, 041042 (2024)) predict S ≈ 2.17 with the photoelectron's
energy post-selected and 2.45 with energy and angle (2.285 at 87° and 8 eV) for argon in a circularly polarized
three-cycle pulse at 5 × 10¹³ W/cm² and 2 eV photons, the ion's spin-orbit states read through Λ transitions. The
library's TDCIS conserves m (linear polarization), so the circular field is a cluster task for an independent code:
RMT, semi-relativistic and for arbitrary polarization (Brown et al., Comput. Phys. Commun. 250, 107062 (2020)), built in
Phase B on this cluster.

**Runs.** `pc8_field` writes RMT's `EField.inp` (E_x and E_y of the circular pulse every 0.01 a.u.); the operator
sets up argon with the 3p⁻¹ ²P_{3/2,1/2} and 3s⁻¹ targets (Breit-Pauli), all M_L the field couples, and returns the
outer-region channel amplitudes and RMT's channel-resolved photoelectron distributions; at most 2,000 core-h and
about six hours of set-up effort, then report and stop.

**What it decides.** Nothing in the merge: at the integration the library forms the ion-photoelectron state from the
channels and computes S with the paper's settings (the Λ transitions' Ω_b/Ω_a and Ω_eff T); stated now: S with the
energy post-selected within 0.1 of 2.17, and with energy and angle within 0.1 of 2.45.

## PC-9: the B-C coherence of SiH4 (record `nuclear_motion_sih4`)

**Why.** Matselyukh et al. (Nat. Phys. 18, 1206 (2022)) measured in neutral silane the beat of the B state (2t₂ →
4a₁) and the C state (2t₂ → 5a₁, Rydberg-like) at 1.31-1.39 fs, its decoherence within 15 fs and a revival at 40-55
fs. Release 2.25.0's TDA scan of the totally symmetric stretch found B at 9.84 eV and no C among its 24 states, and the
stretch alone does not decohere the coherences it found.

**Runs.** `pc9_hessian` (the RHF/aug-cc-pVDZ Hessian and normal modes at the experimental geometry, Si-H 1.4798 Å),
then `pc9_eom`: the 40 lowest EOM-EE-CCSD singlets (PySCF) at the equilibrium in aug-cc-pVDZ and aug-cc-pVTZ, and at
q = ±1, ±2 (dimensionless) along one component of each of the t₂ bend, the e bend, the a₁ stretch and the t₂ stretch.

**What it decides.** `check_beat_in_1.31_1.39fs`: the B-C gap at the equilibrium gives a beat within the measured
1.31-1.39 fs (a gap of 2.97-3.16 eV); documented, with two predictions stated now: the multimode harmonic model of B
and C (`manybody.nuclear_motion`) decoheres within 15 fs and revives at 40-55 fs.

## What the integration does

Release 2.26.0 (or the next) reads `summary_phase_c.json`: C16 and C17 scored (their recorded failures removed or kept
with the outcome), `nondipole-3d-longitudinal` re-scored with the converged share, the records `tdcasscf_c15`,
`emulators_k9`, `supermodes_p10`, `maxwell_bloch_p11`, `nuclear_motion_sih4` and `ruberti2024` extended with the
cluster's checks, and the roadmap's gate G3 closed.
