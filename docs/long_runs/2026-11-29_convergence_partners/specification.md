# The convergence-partner runs

Issued on 2026-11-20 and returned on 2026-11-29 (ultrafastq 3.1.3 on Princeton Della; 362 tasks, 1,805 core-hours).
Each family below repeats a comparison of the validation suite at the settings that decide it: partners in the
angular-momentum cutoff, the time step, the radial grid, the box, the basis set or the bond dimension, an independent
code at tighter tolerances, or the release on another machine. The settings of each family were fixed and each
criterion was stated before the runs; nothing was tuned to an expected value, and a family whose criterion is not met
is reported as it came out. `analysis.py` applies the criteria to the returned values
(`data/extract.json`), and `ultrafastq.benchmarks.long_runs.convergence_partners` computes the comparisons of the
suite from them: a comparison that meets its criterion is a check, one that does not is a limit of validity
(`ultrafastq.benchmarks.limits`, `docs/capabilities.md`). Two comparisons rest on a run that was not sound (the
CAS(2,9) run of F2-6, whose step was unstable, and SALMON's runs of F5-1, which fail the acceptance of a run): the
ladder and ground-state runs repeated them (`docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/specification.md`). The
criterion of F2-10 is scored with the squeezing of de la Pena et al. read as in their Eq. (9), a reading chosen after
the runs (record `delapena2025qed`).

| Family | Area | What runs | Criterion | Size |
|---|---|---|---|---|
| F1-1 | 3D TDSE | Hydrogen's strong node at 2.5e15 W/cm^2 (8-cycle sin^2 pulse at 800 nm, FE-DVR, length gauge) with l_max at 1, 1.5 and 2 times the grid rule's and half the time step at the largest | the ends at l_max x 1.5 and x 2 both valid and within 0.1 order, and the half step within 0.1 order of l_max x 2 | 4 runs, about 70 core-h |
| F1-2 | 3D TDSE | Hydrogen's photoelectron spectrum at 1.4 and 2.8 I_sat (l_max 300) with the recording surface at 30, 45, 60 and 90 a.u. and 400 or 800 a.u. of field-free propagation, the absorber four quiver amplitudes beyond the surface | at 1.4 I_sat the 5-8 Up median within 0.1 decade and the end within 3 % between the surfaces at 60 and 90 a.u.; the median within 0.1 decade between 400 and 800 a.u. of field-free propagation; at 2.8 I_sat an end on the grid of the two largest surfaces | 10 propagations and 20 spectrum chunks, about 200 core-h |
| F1-3 | 3D TDSE | Argon at 1600 nm and 0.8e14 W/cm^2: Qprop 3.2 with half the radial step (0.00625 a.u.) against the native solver | the plateau harmonics of the two codes within 1 dB rms after the mean | one native run and one Qprop run, about 25 core-h |
| F1-4 | 3D TDSE | The stratified and quasi-Monte Carlo importance estimators of the trajectory level (hydrogen, 800 nm, 8 cycles, 2, 4 and 10 modes at 0.35 and 0.5 I_sat; 128 and 512 waveforms, ten replicas) | the replicas' spread of the end at most 0.5 order at 128 waveforms for one of the two estimators at every point | 240 runs, about 12 core-h |
| F1-5 | 3D TDSE | The array-namespace batch of `tdse3d` with CuPy on one GPU against the compiled batch | the dipole within 1e-12 and the acceleration within 1e-11 of their largest values; the timing is documented | 2 GPU jobs |
| F1-6 | 3D TDSE | The velocity-gauge kernel timed on an exclusive node | bit-for-bit agreement of the two kernels; the speed-up is documented | 1 node job |
| F2-1 | many electrons | Xenon's strong-field TDCIS (holes 4d, 5s, 5p; l_max 120) in the pulse of Pabst and Santra (1.69 um, 1.7e14 W/cm^2) at energy cutoffs of 25 and 30 hartree, and below saturation at 2.2 um and 1.0e14 W/cm^2 | the velocity-form yields over 90-110 eV and 60-125 eV within 1 dB between the two cutoffs; the 2.2 um runs end with at least half the ground state | 5 checkpointed runs, about 1,400 core-h |
| F2-2 | many electrons | RMT's run near xenon's giant resonance with half the time step and with half the outer radial spacing | RMT and TDCIS within 3 dB rms over 5 eV bins in 30-150 eV, counted when each code's partners move its bins by at most 1 dB | 2 RMT runs, about 950 core-h |
| F2-3 | many electrons | Krypton's ionic coherence by TDCIS at l_max 14 and 18 and energy cutoffs of 4 and 6 hartree, and its focal average over eight intensities | the degree of coherence within 0.01 and the population ratio within 5 % between the partners; the converged value against the measured 0.63 is documented | 11 runs, about 30 core-h |
| F2-4 | many electrons | Argon's Bell test by circular-field TDCIS at l_max 10, 12 and 14 | the largest CHSH value within 0.05 and the ionization within 10 % between l_max 12 and 14 | 3 runs, about 10 core-h |
| F2-5 | many electrons | Helium's channels at l_max 12, 16, 20 and 24 | the yield within 2 % and H3-H13 within 0.1 dB rms between the two largest l_max | 4 runs, about 5 core-h |
| F2-6 | many electrons | TD-CASSCF of helium with the norm balance: CAS(2,2), CAS(2,5) at two time steps and CAS(2,9) from checkpoints | every run's norm at most 1 + 1e-12; the dipole of CAS(2,5) within 1e-3 between the steps; CAS(2,5) against CAS(2,9) within 1 dB rms at H3-H13 | 4 checkpointed runs, about 400 core-h |
| F2-7 | many electrons | SiH4's EOM-CCSD excitation energies in aug-cc-pVQZ at the equilibrium | the B-C beat within the measured 1.31-1.39 fs, documented either way with the sequence of basis sets | 1 run on 16 cores, about 380 core-h |
| F2-8 | many electrons | SiH4's eight degenerate modes together as one matrix product state (two-site TDVP, 0-80 fs) at bond dimensions 32, 48 and 64 | the coherence of the degenerate modes within 2e-2 between bond dimensions 48 and 64 | 3 runs on 16 cores, about 240 core-h |
| F2-9 | many electrons | The chain of three harmonic modes against the star in the original modes at Fock cutoffs 5 and 6 | the photon numbers within 1e-4 of the star's at cutoff 6, the difference falling from cutoff to cutoff | 2 runs, about 4 core-h |
| F2-10 | many electrons | The squeezed driver of de la Pena et al. at the reference's settings (nine cycles, alpha_0 = 10.46, a 120 a.u. box): the exact single-mode engine at four squeezing strengths and two time steps, and 2,000 Ehrenfest trajectories | the H13-H29 yields within 0.1 decade rms between the steps; the plateau's geometric-mean yield ratio between phase squeezing 5 and 1 below 0.9 | 8 runs, about 7 core-h |
| F3-1 | propagation | Luna.jl at relative tolerances of 1e-11 and 1e-12 on the three cases of the envelope cell | Luna's two runs within a quarter of each tolerance of one another, and the library's UPPE within the tolerances (2e-4 peak intensity, 2e-5 energy, 0.2 dB exit spectrum) of the 1e-11 run | 6 Luna.jl runs, under 5 core-h |
| F4-1 | expansion routes | The exact single-mode model and the expansion routes at 196, 400 and 784 photons in boxes of 120, 240 and 480 a.u. | the exact amplitudes and the routes within 2 % at H3-H9 between the two largest boxes; in the largest box every route within 5 % at H3 and H5 and the best route within 10 % at H7 and H9 | 18 runs, about 15 core-h |
| F5-1 | independent codes | The six TDDFT lines of neon and argon with Octopus and SALMON from the library's runners, and the library's side | every line runs and the kick's dipole is read back; the codes agree within 10 % | 6 TDDFT jobs and 4 runs, about 40 core-h |
| F6-1 | reproduction | Level 2 of the reproduction with the release on one node | every rule reproduces within its tolerances | about 100 core-h |

## The comparisons each family repeats

The comparison of the suite on the left was computed at the earlier settings; it is listed as repeated
(`ultrafastq.benchmarks.limits.REPEATED`) with the comparison of these runs that takes its place.

| Family | Comparison at the earlier settings |
|---|---|
| F1-1 | `tdse3d_clamp_factor/strong_node_at_2p5e15_certified` |
| F1-1 | `tdse3d_clamp_factor/strong_nodes_certified_at_finer_partners` |
| F1-1 | `tdse3d_clamp_factor/strong_nodes_certified_at_l_max_and_dt_partners` |
| F1-2 | `photoelectron_plateau_3d/end_at_1p4_isat_against_the_surface` |
| F1-2 | `photoelectron_plateau_3d/end_at_2p8_isat_against_the_surface` |
| F1-2 | `photoelectron_plateau_3d/end_at_2p8_isat_on_the_grid` |
| F1-2 | `photoelectron_plateau_3d/single_shot_growth_within_the_model_term` |
| F1-3 | `tdse3d_against_qprop/codes_within_1db_with_the_wider_absorber` |
| F1-3 | `tdse3d_against_qprop/native_and_qprop_harmonics_within_1db` |
| F1-4 | `clamp_factor_estimators/trajectory_estimators_reach_half_an_order_cheaply` |
| F2-1 | `tdcis_xenon_hhg/partners_within_1db` |
| F2-1 | `tdcis_xenon_hhg/strong_field_runs_below_saturation` |
| F2-2 | `tdcis_xenon_hhg/rmt_and_tdcis_harmonics_within_3db` |
| F2-5 | `molecular_channels_against_trecx/he_converged_in_l_max` |
| F2-6 | `tdcasscf_ladder/ladder_converged_1db` |
| F2-6 | `tdcasscf_ladder/norm_at_most_1_plus_1e-5` |
| F2-7 | `silane_vibronic_coherence/beat_in_the_measured_bracket` |
| F2-8 | `vibronic_sih4/degenerate_modes_converged_in_the_bond_dimension` |
| F2-9 | `qed_mode_chain/chain_photon_numbers_match_the_star` |
| F2-10 | `delapena2025qed/multi_trajectory_ehrenfest_only_partly_reproduces_the_squeezing` |
| F2-10 | `delapena2025qed/phase_squeezing_suppresses_the_plateau` |
| F3-1 | `uppe_against_luna/envelope_cell_decided_at_rtol_1e9` |
| F3-1 | `uppe_against_luna/uppe_against_luna` |
| F4-1 | `expansion_routes_fixed_field/a_route_meets_the_exact_at_h7_h9` |
| F4-1 | `qed_expansion_routes/a_route_at_h7_h9_in_the_doubled_box` |
| F4-1 | `qed_expansion_routes/routes_at_h3_h5_in_the_doubled_box` |
| F4-1 | `qed_expansion_routes/the_box_does_not_shape_the_comparison` |
| F5-1 | `tddft_adapters/tddft_against_octopus_or_salmon` |
| F5-1 | `tddft_lines/tddft_lines_ran` |
| F6-1 | `reproduction_at_scale/level_2_reproduces_on_the_cluster_with_2_24_0` |

The families F1-5, F1-6, F2-3 and F2-4 repeat no comparison of the suite: they run at production settings records
whose workstation settings pass (the GPU batch, the kernel timing, krypton's ionic coherence, argon's Bell test).
