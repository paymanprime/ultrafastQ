# SPDX-License-Identifier: MIT
"""What the validation suite reports beside its checks.

A check of the suite is a comparison inside the documented domain of what it tests: it passes or it fails.  The
records also compute three kinds of comparison that are not checks, and this module names them:

* a **limit of validity** (``LIMITS``) -- a comparison outside that domain: an approximate model against the exact
  computation beyond its documented accuracy (``model``), a model against a measurement or a published result that it
  does not reproduce (``measurement``), a registered prediction that did not hold (``prediction``), a hypothesis that
  the data reject (``hypothesis``), a value without a convergence certificate (``uncertified``), or two independent
  codes, or the release on another machine, that differ by more than the stated agreement (``agreement``).  The suite stores
  each with its value and its criterion (``suite["limits"]``); ``docs/capabilities.md`` and the Supplemental
  Material tabulate them, and the capability is documented with that limit.  A scored prediction of the registry that is
  inconsistent is a limit of kind ``prediction`` whether or not it is listed here;
* a comparison **repeated at converged settings** (``REPEATED``) -- one at a coarser grid, a less accurate integrator
  or an earlier release of the library; the suite holds the comparison named there;
* a comparison with an independent code that needs **data its authors hold** (``UNAVAILABLE``) -- the route is listed
  as unavailable (``docs/capabilities.md``).

``tests/test_limits.py`` holds the three tables to the records: every entry is computed by its record, and none is a
check of the suite."""
from __future__ import annotations

from typing import Any, Iterable

__all__ = ["KINDS", "LIMITS", "REPEATED", "UNAVAILABLE", "status", "split", "rows", "counts", "latex"]

KINDS = {
    "model": "an approximate model beyond its documented accuracy",
    "measurement": "a model against a measurement or a published result",
    "prediction": "a registered prediction that did not hold",
    "hypothesis": "a hypothesis that the data reject",
    "uncertified": "a value without a convergence certificate",
    "agreement": "independent codes, or the release on another machine, beyond the stated agreement",
}

# (record, check) -> (kind, what the comparison finds, how the capability is documented)
LIMITS: dict[tuple[str, str], tuple[str, str, str]] = {
    ('clamp_factor_estimators', 'node_quadrature_bias_of_c_within_the_uncertainty'): ('model',
        'the midpoint-node quadrature of c is biased by 0.13 against the unbiased estimate (0.1 stated)',
        'the unbiased estimators are the default of the clamp scans'),
    ('clamp_factor_estimators', 'stored_c_within_their_uncertainty'): ('model',
        'the unbiased estimators move midpoint-node values of c by up to 0.21',
        'the unbiased estimators are the default of the clamp scans'),
    ('consistency_matrix', 'orbit_sfa_c_dense_8'): ('model',
        'the orbit model from the dense spectrum: 6.4 % rms at 8 cycles',
        'documented with the above'),
    ('consistency_matrix', 'orbit_sfa_c_peak_envelope_8'): ('model',
        'the orbit model of c misses 5 % at 8 cycles (15 % low)',
        'documented: 5 % at 16-32 cycles only'),
    ('coulomb_orbits_against_3d', 'quantum_orbits_against_the_full_tail_3d'): ('model',
        "quantum orbits miss hydrogen's full-tail 3D map (Hellinger 0.23)",
        'documented'),
    ('coulomb_orbits_against_3d', 'scts_against_the_full_tail_3d'): ('model',
        'coherent SCTS far from the full-tail map (Hellinger 0.485)',
        'documented'),
    ('coulomb_orbits_caustics', 'quantum_orbits_against_the_full_tail_3d_uniform'): ('model',
        "the uniform sum at folds leaves hydrogen's map unchanged (0.230 against 0.2)",
        'documented'),
    ('delapena2026entanglement', 'cauchy_schwarz_violation_between_harmonics'): ('measurement',
        'the Cauchy-Schwarz violation between harmonics is not reproduced once the propagator starts from its stationary ground state',
        'documented with the stationary ground state (a non-stationary start radiates without a drive)'),
    ('emulators', 'cokriging_average_within_two_sigma'): ('model',
        "co-kriging on 24 ADK and 6 TDSE points lies 3.3 standard deviations from the 1D TDSE's average: its error is too small",
        'documented in uq.emulators: the error takes rho and the kernel as known and is too small when the expensive points do not resolve the discrepancy (60 % coverage at six TDSE points, 90 % at twelve)'),
    ('engines_continuum', 'qrs_photoelectron_plateau_within_a_factor_3_of_3d'): ('model',
        'QRS with the exact elastic cross-section leaves 3D 5.8-15x above',
        "QRS's validity documented"),
    ('engines_orbits', 'quantum_orbits_against_the_3d_tdse_for_hydrogen'): ('model',
        "Coulomb quantum orbits meet two of three measures of hydrogen's 3D map",
        'validity documented'),
    ('heimerl2024', 'bsv_fano_chi2_one_mode_number'): ('hypothesis',
        'the gamma-mixed Poisson law with one mode number is rejected by the six BSV Fano factors of Heimerl 2024 (p = 0.007)',
        "the reproduction's protocol takes the model with a yield compression (heimerl2024/bsv_fano_chi2, p = 0.21)"),
    ('macroscopic_rzt', 'rzt_bsv_end_with_the_exact_reading'): ('model',
        '(r, z, t) BSV end 12 orders above the peak model with the exact reading',
        "the peak model's domain"),
    ('macroscopic_rzt', 'rzt_bsv_end_with_the_output_at_220_samples'): ('model',
        '(r, z, t) ends 14 orders above the peak-intensity model for BSV',
        'the peak-intensity model is documented as invalid for BSV drivers'),
    ('macroscopic_rzt', 'rzt_bsv_end_with_the_output_by_the_headroom'): ('model',
        '(r, z, t) BSV end 8 orders above the peak model',
        'with the exact source reading 12 orders above (rzt_bsv_end_with_the_exact_reading)'),
    ('macroscopic_rzt', 'rzt_coherent_ends_with_the_exact_reading'): ('model',
        'two coherent configurations at 2 I_sat in the focus 12 orders below the model',
        "the peak model's domain"),
    ('maxwell_bloch_gain', 'gain_narrowing_hermitian'): ('prediction',
        'no gain narrowing below the natural line',
        'the registry scores it as inconsistent'),
    ('maxwell_bloch_gain', 'gain_narrowing_phenomenological'): ('prediction',
        'no gain narrowing (phenomenological noise)',
        'the registry scores it as inconsistent'),
    ('maxwell_bloch_gain', 'hermitian_within_4sigma'): ('model',
        'the Hermitian noise overestimates the exact cascade of 4-7 emitters by 5-8 %',
        'the domain of the noise models documented (record maxwell_bloch_cascade_domain): exact for one emitter, a property of the equations for cascades'),
    ('molecular_channels', 'n2_single_centre_hartree_fock_documented'): ('model',
        "N2's single-centre Hartree-Fock energy lies 0.54 hartree above PySCF's at l_max 12 (0.90 at l_max 8)",
        'documented: the channels of a molecule are a tool whose single-centre convergence is checked case by case, not results'),
    ('nuclear_motion_sih4', 'one_mode_model_against_the_measurement'): ('measurement',
        "SiH4's totally symmetric stretch alone decoheres the pair of states in 64 fs at the earliest, where 15 fs is measured",
        'documented: one mode does not decohere the pair; the multimode and the vibronic models re-test it (silane_vibronic_coherence, vibronic_sih4)'),
    ('photoelectron_plateau_3d', 'absorber_tested_as_the_cause'): ('hypothesis',
        "the absorber is not the cause of the end's surface dependence",
        'a hypothesis rejected'),
    ('photoelectron_plateau_3d', 'coulomb_tail_plateau_within_a_factor_3'): ('model',
        "argon's plateau 5.5-8.6x above SFA with the tail cut",
        'documented'),
    ('photoelectron_plateau_3d', 'plateau_end_within_6pct_of_the_law_on_converged_grids'): ('model',
        'converged: 3.4-7.9 % below the law above 0.5 x 4.25e14',
        "the law's domain documented"),
    ('photoelectron_plateau_3d', 'plateau_end_within_6pct_of_the_sfa_on_converged_grids'): ('model',
        'converged 3D end -6.9 to -7.2 % from the SFA at 0.6-0.8',
        'documented'),
    ('photoelectron_plateau_3d', 'plateau_height_against_qrs_on_converged_grids'): ('model',
        'QRS 5.2-10.2x below the converged 3D plateau',
        'documented'),
    ('photoelectron_plateau_3d', 'plateau_height_against_the_first_born_sfa_on_converged_grids'): ('model',
        'converged plateau 104-179x the first-Born SFA',
        "the first-Born SFA's plateau height documented as invalid"),
    ('predictions', 'noise_induced_even_harmonics__877f0f4a9c41bc0a'): ('prediction',
        'the noise-induced even harmonic 4.55x the prediction',
        'the registry scores it as inconsistent'),
    ('predictions', 'saturation_intensity__04a7e7b229f7553f'): ('prediction',
        'I_sat +1.69 % against the 1 % budget',
        'the registry scores it as inconsistent'),
    ('predictions', 'saturation_intensity__d4c8ab45bf762955'): ('prediction',
        'I_sat +1.60 % against the 1 % budget',
        'the registry scores it as inconsistent'),
    ('qed_expansion_routes', 'expansion_not_worse_with_784_photons'): ('model',
        'the order-2 Wigner route at H9 worsens with more photons',
        "the expansion's domain documented (H3-H5)"),
    ('qrs_against_3d', 'qrs_within_3db_of_3d_harmonics'): ('model',
        'QRS-corrected SFA 3.42-4.57 dB from 3D',
        "QRS's harmonic accuracy documented"),
    ('quantum_driver_bunching', 'sfa_g2_within_0p62_of_3d_at_400_samples'): ('model',
        "the SFA's g2 at H3 0.73 decades below 3D with the headroom",
        'with r8_1'),
    ('quantum_driver_bunching', 'sfa_g2_within_the_model_spread_at_120_samples'): ('model',
        "the SFA's g2 at H3 0.73 decades below 3D",
        "the SFA's g2 documented as invalid at H3"),
    ('quantum_orbits', 'coulomb_corrected_sfa_within_3_db_of_3d'): ('model',
        'the Coulomb-corrected SFA lies 3.03-3.30 dB rms from 3D against 3 dB',
        'its documented accuracy: 3.0-3.3 dB'),
    ('silane_vibronic_coherence', 'decoherence_within_15fs'): ('prediction',
        'the harmonic model decoheres in 21.3 fs',
        'the vibronic model re-tests it'),
    ('silane_vibronic_coherence', 'revival_in_40_55fs'): ('prediction',
        'no revival within 80 fs in the harmonic model',
        'the vibronic model re-tests it'),
    ('solids', 'cutoff_against_ghimire_2011'): ('measurement',
        "ZnO's single-line spectrum ends at H29.1 at 0.6 V/A, 0.1 order beyond the criterion H21-H29, where Ghimire 2011 sees H25",
        'the ZnO model is documented as not reproducing the measured cutoff'),
    ('tdse3d_clamp_factor', 'argon_and_xenon_c_with_one_replica'): ('uncertified',
        "argon's 3D clamp factor rests on one replica, whose ensemble ends are floors; xenon's level is certified by four replicas",
        "argon's 3D value is reported as uncertified"),
    ('tdse3d_clamp_factor', 'importance_stratified_c_lies_in_the_node_band'): ('uncertified',
        "the stratified clamp factor of the Qprop noble-gas runs has no node certificate (the level changes by 7.1 orders between node counts)",
        "reported as uncertified; xenon's level is certified by replicas"),
    ('tdse3d_clamp_factor', 'the_3d_extension_is_largest_at_the_lowest_mean'): ('uncertified',
        'the ordering of the 3D extension across the means rests on levels without a node certificate (8.6 orders between node counts)',
        'reported as uncertified'),
    ('tdse3d_clamp_factor', 'every_point_node_certified'): ('model',
        'the SFA clamp scans are node-certified at 1-2.5e14 W/cm^2 only',
        'the uncertified points are reported as uncertified, never as results'),
    ('tip_emission', 'heimerl2024_tail_at_every_operating_point'): ('measurement',
        'the first-principles tip overpredicts the >=30-electron tail of Heimerl 2024 by 1.5-2.6x',
        "the tip model's documented validity excludes the far tail"),
    ('two_centre_minimum_3d', 'gated_minimum_follows_the_two_centre_bracket'): ('hypothesis',
        'the minimum of a gated half-cycle does not follow k R cos(theta) = pi: the gate holds it in place',
        'documented: the gate may set the minimum; the full pulses test the bracket'),
    ('two_centre_minimum_3d', 'minimum_follows_the_two_centre_bracket'): ('model',
        'at 20 degrees the two-centre minimum lies 3.1 orders off',
        'documented'),
    ('two_centre_minimum_3d', 'qrs_minimum_shift_with_the_angle'): ('model',
        'the QRS minimum drifts with the angle',
        'documented'),
    ('two_colour_even_harmonics', 'prediction_877f0f4a_within_its_budget'): ('prediction',
        'the noise-induced even harmonic is 4.55x the registered prediction',
        'the registry scores it as inconsistent'),
    ('vibronic_sih4', 'vibronic_model_against_the_measurement'): ('measurement',
        'the B-C vibronic model of SiH4 decoheres at 40 fs, where 15 fs is measured (its revival at 51 fs lies in the measured 40-55 fs)',
        'documented: the measured decoherence needs the population transfer to the dark state A, which the B-C model leaves out'),
    ('tdse3d_clamp_factor', 'strong_node_at_2p5e15_certified_in_l_max_and_the_step'): ('uncertified',
        "hydrogen's strong node at 2.5e15 W/cm^2: the end moves by 26 orders on one of three angular grids and by 0.5 order at half the step (0.1 stated); the atom is depleted before the peak (ground state 3e-4), its spectrum beyond H100 lies 110 dB and more below its largest line, and the measure reads the edge of the grid's energy range (H760) as the end",
        'the clamp factor of 3D hydrogen is stated at 0.35 and 0.5 I_sat; the strong node carries no certificate and has no end to certify'),
    ('photoelectron_plateau_3d', 'end_at_1p4_isat_converged_in_the_surface'): ('uncertified',
        "hydrogen's photoelectron median at 1.4 I_sat moves by 0.14 decade between the surfaces at 60 and 90 a.u. (0.1 stated), and the surface at 90 a.u. gives no end",
        'the 3D photoelectron plateau is documented to 0.8 I_sat on converged grids'),
    ('photoelectron_plateau_3d', 'median_converged_in_the_field_free_time'): ('uncertified',
        'the photoelectron median at 2.8 I_sat moves by 0.105 decade between 400 and 800 a.u. of field-free propagation (0.1 stated)',
        'documented with the above'),
    ('photoelectron_plateau_3d', 'end_at_2p8_isat_on_the_grid_of_the_largest_surfaces'): ('uncertified',
        'at 2.8 I_sat the surface at 60 a.u. gives no end and the one at 90 a.u. an end at 37 Up, beyond the grid (15.3 Up)',
        'documented with the above'),
    ('photoelectron_plateau_3d', 'single_shot_growth_within_the_model_term_at_the_partners'): ('uncertified',
        "the single-shot growth of the end to 2.8 I_sat lies 33 % below the orbit model's (6 % stated), from an end the grid does not hold",
        "the model term of the photoelectron predictions is stated to 0.8 I_sat"),
    ('photoelectrons', 'sfa_electron_clamp_against_the_orbit_model'): ('model',
        "the SFA's electron clamp factor lies 34 % (Ar) and 7 % (H) below the orbit model's (6 % stated); the single-shot growth of the 3D TDSE, 33 % below both, does not decide between them",
        'the photoelectron predictions carry the model term; the two models are documented with this difference'),
    ('tdse3d_against_qprop', 'codes_within_1db_at_half_the_radial_step'): ('agreement',
        "the native 3D TDSE and Qprop 3.2 differ by 1.11 dB rms over argon's plateau at 1600 nm (1 dB stated, 3.9 dB at H81); the partners of both codes (radial step, l_max, time step, absorber) move their peaks by 0.16 dB at most",
        'the two codes are documented within 1.1 dB at 1600 nm, each converged in its own grid'),
    ('clamp_factor_estimators', 'stratified_and_qmc_importance_reach_half_an_order_at_128'): ('model',
        'the stratified and quasi-Monte Carlo importance estimators spread by 3.7 and 4.9 orders at 128 waveforms and by 2.7 and 1.9 at 512 (0.5 stated)',
        "the trajectory level states its end with the replicas' spread"),
    ('tdcis_xenon_hhg', 'enhancement_within_half_a_decade_at_the_cutoff_30'): ('measurement',
        "xenon's interchannel enhancement at the converged energy cutoff: 2.2 in its largest 5 eV bin and 1.4 over 60-125 eV (2.9 and 2.2 below saturation at 2.2 um), against the order of magnitude that Pabst and Santra report",
        'documented: the enhancement of the TDCIS spectrum is a factor of 1.4 to 2.9, not an order of magnitude'),
    ('tdcis_xenon_hhg', 'rmt_and_tdcis_within_3db_with_converged_partners'): ('agreement',
        "RMT and TDCIS differ by 5.3 dB rms over xenon's 30-150 eV bins after a mean of -10.8 dB (3 dB stated); RMT's partners move it by 0.07 dB, TDCIS's cutoff partner by 1.4 dB",
        "xenon's strong-field spectra of the two codes are documented with this difference"),
    ('records_at_scale', 'krypton_coherence_converged_in_l_max'): ('uncertified',
        "krypton's degree of coherence moves by 0.015 between l_max 14 and 18 (0.01 stated): 0.652 at l_max 18, 0.663 in the focal average, 0.63 measured",
        'the coherence is stated to 0.02'),
    ('records_at_scale', 'argon_bell_value_converged_in_l_max'): ('uncertified',
        "argon's ionized fraction (5e-7) moves by 13 % between l_max 12 and 14 (10 % stated); the CHSH value 2.734 is converged to 0.0015",
        'the CHSH value is stated; the ionized fraction carries no certificate'),
    ('silane_vibronic_coherence', 'beat_in_the_measured_bracket_at_aug_cc_pvqz'): ('uncertified',
        "the vertical B-C beat of SiH4 from EOM-CCSD is 1.31, 1.46 and 1.63 fs in aug-cc-pVDZ, aug-cc-pVTZ and aug-cc-pVQZ (measured: 1.31-1.39 fs): it moves by as much from the triple to the quadruple basis as from the double to the triple, the Rydberg state C falling by 0.2-0.3 eV each time",
        'the vertical gap is documented without a basis-set limit: the singly augmented sequence does not converge the Rydberg state'),
    ('silane_vibronic_coherence', 'degenerate_modes_converged_at_bond_64'): ('uncertified',
        "SiH4's degenerate modes: the coherence moves by 0.024 between bond dimensions 48 and 64 (0.02 stated), the discarded weight 0.16",
        'the vibronic model with the degenerate modes is documented at bond dimension 64 without a certificate'),
    ('qed_expansion_routes', 'box_converged_between_240_and_480'): ('uncertified',
        'the exact amplitudes and the routes move by up to 17 % at H3-H9 between the boxes of 240 and 480 a.u. (2 % stated)',
        'the expansion routes are compared in one box at a time; the box dependence of the exact solution is open'),
    ('qed_expansion_routes', 'routes_at_h3_h5_in_the_480_box'): ('model',
        'in the 480 a.u. box the routes miss the exact H3 and H5 by up to 24 % (5 % stated)',
        'documented with the above'),
    ('qed_expansion_routes', 'a_route_at_h7_h9_in_the_480_box'): ('model',
        'in the 480 a.u. box the best route misses the exact H7 and H9 by 17 % at 196 photons and by more at 400 and 784 (10 % stated)',
        'documented with the above'),
    ('reproduction_at_scale', 'level_2_reproduces_on_the_cluster_with_3_1_3'): ('agreement',
        'level 2 on the cluster: 74 of 104 rules reproduce, 27 differ and 3 need JAX; run again on the release machine, 13 '
        'differ because their stored outputs were older than the code (regenerated in this release), 4 because of a fault '
        'of the library that made them depend on the machine (corrected), 4 because of texts and package versions, 5 because '
        'the round-off moves quantities that amplify it or ends at thresholds, and the stored suite reads the others',
        'levels 0 and 1 reproduce on the release machine; level 2 on another machine is documented with these differences'),
    ('tdcasscf_ladder', 'cas_2_5_against_cas_2_9_within_1db'): ('uncertified',
        "helium's harmonics H3-H13 move by 2.0 dB rms from CAS(2,5) to CAS(2,9), each converged in the time step (1 dB stated): "
        '4.7 dB at H9, the weakest of the six lines, and 0.66 dB over the other five',
        'the TD-CASSCF spectrum is reported without a convergence certificate in the active space; the runs are accepted and '
        'converged in the step, and a larger active space is a requested run (F2-17)'),
    ('tddft_lines', 'octopus_and_salmon_p_levels_within_5_millihartree'): ('agreement',
        "the outer p levels of Octopus 15.1 and SALMON 2.2.2 differ by 1.0e-2 (neon) and 4.3e-2 hartree (argon) at every grid "
        'spacing from 0.3 to 0.15 bohr (5e-3 stated), so their kicks are not compared: SALMON 2.2.2 takes the local potential of a '
        "psp8 pseudopotential as zero beyond the file's table in an isolated system, and the radial pseudo-atom with that cut "
        "reproduces its levels while Octopus's lie at the pseudopotentials' own",
        "Octopus is the TDDFT reference of the adapters; the runner gives SALMON the table continued with the Coulomb tail, and "
        "SALMON's runs with it are a requested run (F5-3)"),
}

# (record, check) -> the comparison at converged settings that the suite holds
REPEATED: dict[tuple[str, str], str] = {
    ('emulators_at_scale', 'emulated_within_2sigma_64'):
        'emulators_at_scale/log_gp_within_2sigma_all',
    ('maxwell_bloch_gain', 'gain_scan_finite'):
        'maxwell_bloch_cascade_domain/strong_coupling_converges_in_the_step',
    ('photoelectron_plateau_3d', 'end_against_l_max_and_the_surface_to_0p8_isat'):
        'photoelectron_plateau_3d/converged_grids_converged',
    ('photoelectron_plateau_3d', 'plateau_end_follows_the_cutoff_law_on_a_12_up_grid'):
        'photoelectron_plateau_3d/plateau_end_within_6pct_of_the_law_on_converged_grids',
    ('photoelectron_plateau_3d', 'plateau_end_within_6pct_of_the_law_to_0p8_isat'):
        'photoelectron_plateau_3d/plateau_end_within_6pct_of_the_law_on_converged_grids',
    ('photoelectron_plateau_3d', 'plateau_height_against_the_first_born_sfa_on_a_12_up_grid'):
        'photoelectron_plateau_3d/plateau_height_against_the_first_born_sfa_on_converged_grids',
    ('qed_expansion_routes', 'seven_quanta_ratio_grid_certificate_converges'):
        'the certificate fock_ratio (docs/data/convergence.json)',
    ('reproduction_at_scale', 'container_runs_the_smoke_records_with_2_22_0'):
        'reproduction_at_scale/container_runs_the_smoke_records_with_2_24_0',
    ('reproduction_at_scale', 'containers_build'):
        'reproduction_at_scale/container_runs_the_smoke_records_with_2_24_0',
    ('reproduction_at_scale', 'level_2_reproduces_on_the_cluster_with_2_15_1'):
        'reproduction_at_scale/level_2_reproduces_on_the_cluster_with_3_1_3',
    ('reproduction_at_scale', 'level_2_reproduces_on_the_cluster_with_2_22_0'):
        'reproduction_at_scale/level_2_reproduces_on_the_cluster_with_3_1_3',
    ('reproduction_at_scale', 'workflows_accept_on_the_cluster_with_2_15_1'):
        'reproduction_at_scale/workflows_accept_on_the_cluster_with_2_24_0',
    ('reproduction_at_scale', 'workflows_accept_on_the_cluster_with_2_22_0'):
        'reproduction_at_scale/workflows_accept_on_the_cluster_with_2_24_0',
    ('solid_zone_average', 'zone_average_against_ghimire_2011'):
        'solids/cutoff_against_ghimire_2011',
    ('tdcis_argon_channels', 'channels_complete'):
        'tdcis_argon_channels/l_max_partner_within_tolerance',
    ('tdcis_xenon_hhg', 'strong_field_tdcis_ran'):
        'tdcis_xenon_hhg/strong_field_runs_numerically_sound',
    ('tdse3d_clamp_factor', 'hydrogen_level_certified_by_four_replicas'):
        'tdse3d_clamp_factor/hydrogen_level_certified_by_eight_replicas',
    ('tdse3d_clamp_factor', 'importance_replicas_agree_at_035'):
        'tdse3d_clamp_factor/hydrogen_level_certified_by_eight_replicas',
    ('tdse3d_clamp_factor', 'xenon_c_in_the_band_from_one_replica_of_48_shots'):
        'tdse3d_clamp_factor/xenon_c_in_the_band_from_replicas_3_and_4',
    ('tdse3d_clamp_factor', 'xenon_c_in_the_band_with_the_output_by_the_headroom'):
        'tdse3d_clamp_factor/xenon_c_in_the_band_from_replicas_3_and_4',
    ('tdse3d_clamp_factor', 'xenon_level_certified_by_two_replicas'):
        'tdse3d_clamp_factor/xenon_level_certified_by_four_replicas',
    ('tdse3d_hydrogen', 'the_3d_level_is_node_stable'):
        'tdse3d_clamp_factor/hydrogen_level_certified_by_eight_replicas',
    ('two_centre_minimum_3d', 'tilted_80_degrees_converged_in_m'):
        'two_centre_minimum_3d/minimum_converged',
    ('two_colour_even_harmonics', 'reference_even_floor_100_times_below_odd'):
        'two_colour_even_harmonics/measurement_linear_windowed_and_converged',
    ('uppe_against_luna', 'envelope_limit_against_luna_at_rtol_1e7'):
        'uppe_against_luna/envelope_limit_against_luna_at_rtol_1e9',
    ('tdse3d_clamp_factor', 'strong_nodes_certified_at_l_max_and_dt_partners'): 'tdse3d_clamp_factor/strong_node_at_2p5e15_certified_in_l_max_and_the_step',
    ('tdse3d_clamp_factor', 'strong_nodes_certified_at_finer_partners'): 'tdse3d_clamp_factor/strong_node_at_2p5e15_certified_in_l_max_and_the_step',
    ('tdse3d_clamp_factor', 'strong_node_at_2p5e15_certified'): 'tdse3d_clamp_factor/strong_node_at_2p5e15_certified_in_l_max_and_the_step',
    ('photoelectron_plateau_3d', 'single_shot_growth_within_the_model_term'): 'photoelectron_plateau_3d/single_shot_growth_within_the_model_term_at_the_partners',
    ('photoelectron_plateau_3d', 'end_at_2p8_isat_on_the_grid'): 'photoelectron_plateau_3d/end_at_2p8_isat_on_the_grid_of_the_largest_surfaces',
    ('photoelectron_plateau_3d', 'end_at_2p8_isat_against_the_surface'): 'photoelectron_plateau_3d/end_at_2p8_isat_on_the_grid_of_the_largest_surfaces',
    ('photoelectron_plateau_3d', 'end_at_1p4_isat_against_the_surface'): 'photoelectron_plateau_3d/end_at_1p4_isat_converged_in_the_surface',
    ('tdse3d_against_qprop', 'native_and_qprop_harmonics_within_1db'): 'tdse3d_against_qprop/codes_within_1db_at_half_the_radial_step',
    ('tdse3d_against_qprop', 'codes_within_1db_with_the_wider_absorber'): 'tdse3d_against_qprop/codes_within_1db_at_half_the_radial_step',
    ('clamp_factor_estimators', 'trajectory_estimators_reach_half_an_order_cheaply'): 'clamp_factor_estimators/stratified_and_qmc_importance_reach_half_an_order_at_128',
    ('tdcis_xenon_hhg', 'strong_field_runs_below_saturation'): 'tdcis_xenon_hhg/runs_at_2p2_um_below_saturation',
    ('tdcis_xenon_hhg', 'partners_within_1db'): 'tdcis_xenon_hhg/e_cut_partners_within_1db',
    ('tdcis_xenon_hhg', 'enhancement_within_half_a_decade'): 'tdcis_xenon_hhg/enhancement_within_half_a_decade_at_the_cutoff_30',
    ('tdcis_xenon_hhg', 'rmt_and_tdcis_harmonics_within_3db'): 'tdcis_xenon_hhg/rmt_and_tdcis_within_3db_with_converged_partners',
    ('molecular_channels_against_trecx', 'he_converged_in_l_max'): 'molecular_channels_against_trecx/he_converged_in_l_max_20_24',
    ('tdcasscf_ladder', 'norm_at_most_1_plus_1e-5'): 'tdcasscf_ladder/norm_at_most_1_with_the_norm_balance',
    ('tdcasscf_ladder', 'ladder_converged_1db'): 'tdcasscf_ladder/cas_2_5_against_cas_2_9_within_1db',
    ('tdcasscf_ladder', 'ladder_converged_1db_with_cas_2_9'): 'tdcasscf_ladder/cas_2_5_against_cas_2_9_within_1db',
    ('silane_vibronic_coherence', 'beat_in_the_measured_bracket'): 'silane_vibronic_coherence/beat_in_the_measured_bracket_at_aug_cc_pvqz',
    ('vibronic_sih4', 'degenerate_modes_converged_in_the_bond_dimension'): 'silane_vibronic_coherence/degenerate_modes_converged_at_bond_64',
    ('qed_mode_chain', 'chain_photon_numbers_match_the_star'): 'records_at_scale/chain_matches_the_star_at_cutoff_6',
    ('uppe_against_luna', 'uppe_against_luna'): 'uppe_against_luna/envelope_cell_against_luna_at_rtol_1e11',
    ('uppe_against_luna', 'envelope_cell_decided_at_rtol_1e9'): 'uppe_against_luna/envelope_cell_against_luna_at_rtol_1e11',
    ('qed_expansion_routes', 'the_box_does_not_shape_the_comparison'): 'qed_expansion_routes/box_converged_between_240_and_480',
    ('qed_expansion_routes', 'routes_at_h3_h5_in_the_doubled_box'): 'qed_expansion_routes/routes_at_h3_h5_in_the_480_box',
    ('qed_expansion_routes', 'a_route_at_h7_h9_in_the_doubled_box'): 'qed_expansion_routes/a_route_at_h7_h9_in_the_480_box',
    ('expansion_routes_fixed_field', 'a_route_meets_the_exact_at_h7_h9'): 'qed_expansion_routes/a_route_at_h7_h9_in_the_480_box',
    ('tddft_lines', 'tddft_lines_ran'): 'tddft_lines/six_lines_ran_and_read_back',
    ('tddft_adapters', 'tddft_against_octopus_or_salmon'): 'tddft_lines/octopus_and_salmon_p_levels_within_5_millihartree',
    ('tddft_lines', 'octopus_and_salmon_within_10pct'): 'tddft_lines/octopus_and_salmon_p_levels_within_5_millihartree',
    ('reproduction_at_scale', 'level_2_reproduces_on_the_cluster_with_2_24_0'): 'reproduction_at_scale/level_2_reproduces_on_the_cluster_with_3_1_3',
}

# (record, check) -> (the route, why it is unavailable)
UNAVAILABLE: dict[tuple[str, str], tuple[str, str]] = {
    ('molecular_channels', 'single_centre_channels_against_trecx_hacc'): ("tRecX's haCC",
        'the comparison of the single-centre channels with haCC waits for the same data'),
    ('molecular_channels_against_trecx', 'channels_against_trecx'): ("tRecX's haCC",
        "haCC's ionic and neutral states of He, N2 and CO come from COLUMBUS data that are not public"),
    ('tdcis_xenon_hhg', 'rmt_semi_relativistic_runs'): ("RMT's semi-relativistic inner region",
        'it needs R-matrix I, whose distribution its authors release on request'),
}


def status(record: str, check: str, passed: bool = True) -> str:
    """``"check"``, ``"limit"``, ``"repeated"`` or ``"unavailable"`` for a comparison that a record computes."""
    key = (str(record), str(check))
    if key in LIMITS or (key[0] == "predictions" and not passed):
        return "limit"
    if key in REPEATED:
        return "repeated"
    if key in UNAVAILABLE:
        return "unavailable"
    return "check"


def split(results: Iterable[Any]) -> tuple[list[Any], list[Any]]:
    """The checks and the limits among a record's results (objects with ``benchmark``, ``check`` and ``passed``); the
    repeated and the unavailable comparisons are in neither."""
    checks, limits = [], []
    for r in results:
        s = status(r.benchmark, r.check, bool(r.passed))
        if s == "check":
            checks.append(r)
        elif s == "limit":
            limits.append(r)
    return checks, limits


def _entry(record: str, check: str) -> tuple[str, str, str]:
    if (record, check) in LIMITS:
        return LIMITS[(record, check)]
    return ("prediction", "the registered prediction lies outside its budget", "the registry scores it as inconsistent")


def rows(limits: Iterable[Any]) -> list[dict[str, Any]]:
    """One row per limit of a suite (``suite["limits"]``), ordered by kind and name: the kind, the record and the
    comparison, what it finds, its value and criterion, and how the capability is documented."""
    order = list(KINDS)
    out = []
    for r in limits:
        kind, what, documented = _entry(str(r.benchmark), str(r.check))
        out.append({"kind": kind, "record": str(r.benchmark), "check": str(r.check), "what": what, "computed": r.computed,
                    "expected": str(r.expected), "documented": documented})
    return sorted(out, key=lambda x: (order.index(x["kind"]), x["record"], x["check"]))


def counts(limits: Iterable[Any]) -> dict[str, int]:
    """The number of limits of a suite per kind."""
    out = {k: 0 for k in KINDS}
    for x in rows(limits):
        out[x["kind"]] += 1
    return out


def _tex(s: str) -> str:
    out = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("^", r"\^{}"), ("~", r"\textasciitilde{}"),
                 ("<=", r"$\leq$"), (">=", r"$\geq$"), ("<", r"$<$"), (">", r"$>$")):
        out = out.replace(a, b)
    return out.replace(r"cm\^{}2", "cm$^2$")


def latex(limits: Iterable[Any]) -> str:
    """The rows of the Supplemental Material's table of limits (three columns: kind, record and comparison, what it
    finds)."""
    lines = []
    for x in rows(limits):
        rec, chk = (_tex(x[k]).replace(r"\_", r"\_\allowbreak{}") for k in ("record", "check"))
        lines.append(f"{_tex(x['kind'])} & \\texttt{{{rec}}} \\newline \\texttt{{{chk}}} & {_tex(x['what'])} \\\\")
    return "\n".join(lines) + "\n"
