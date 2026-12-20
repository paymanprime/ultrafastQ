# SPDX-License-Identifier: MIT
"""Registry of cross-engine consistency checks.

Rule: every engine ships with a cross-check against an independent engine
or a closed form.  ``CROSSCHECKS`` maps each engine module to the tests
that compare it with an independent route; the test suite asserts that
every module listed in :data:`ENGINE_MODULES` has at least one entry, and
the ``crosscheck`` tier (``pytest -m crosscheck``) runs the comparisons.
"""

ENGINE_MODULES = (
    "semiclassical.sfa", "semiclassical.saddlepoint", "media.tdse1d", "media.sbe_multiband", "experiment",
    "dynamics.backaction", "qed.harmonic_conditioning", "nongaussian.lcog", "nongaussian.multimode_lcog",
    "gaussian_multimode", "propagation", "quantum_streaking", "measure.detectors", "measure.xuv_tomography",
    "measure.kraken_noise", "expdata.likelihood", "expdata.tomography_mle", "bsv_source.high_gain", "bsv_source.gain_dependent", "bsv_source.time_ordering", "bsv_source.heavy_tail", "gaussian_multimode.degeneracy", "bsv_source.polarization", "bsv_source.heralded", "bsv_source.geometries", "bsv_source.polarization", "bsv_source.heralded", "bsv_source.geometries",
    "photonic_time_crystal.general_floquet", "structured_light.spatial_gaussian", "su11_interferometer",
    "applications.communication", "applications.qkd_finite_size", "kerr_bsv", "resonant_hhg_entangler",
)

CROSSCHECKS = {
    "semiclassical.sfa": ["crosscheck.test_tdse_vs_sfa_plateau_knee", "validation lewenstein1994/cutoff_law_3p17"],
    "semiclassical.saddlepoint": ["crosscheck.test_saddle_point_vs_periodic_sfa", "strongfield alpha coefficients vs literature"],
    "media.tdse1d": ["crosscheck.test_tdse_vs_sfa_plateau_knee", "ground-state energy -0.5 a.u."],
    "media.sbe_multiband": ["convergence 2D symmetry level", "linear response scaling E^2"],
    "experiment": ["r3 node moments vs closed forms", "spasibko2017 quantitative checks"],
    "dynamics.backaction": ["crosscheck.test_truncated_wigner_vs_gaussian", "temporal-mode vs peak-shear bound"],
    "qed.harmonic_conditioning": ["QuTiP oracle 1e-9 (roadmap_b)", "TMSV analytic anchors"],
    "nongaussian.lcog": ["QuTiP Wigner pointwise 1.3e-15", "identity iii"],
    "nongaussian.multimode_lcog": ["crosscheck.test_multimode_lcog_vs_qutip_two_mode", "GKP QuTiP oracle 1e-5"],
    "gaussian_multimode": ["property tier: uncertainty principle, symplectic invariance", "Duan-Simon vs log-negativity (identity vi)"],
    "propagation": ["Constant yield law analytic", "absorption-channel squeezing vs Kerr decomposition (identity i)"],
    "quantum_streaking": ["spectrogram vs parametrized model (identity ii)", "SFA streaking blur factor B"],
    "measure.detectors": ["ideal click histogram 1e-13", "EMCCD excess noise 2"],
    "measure.xuv_tomography": ["displaced-parity vs Gaussian Wigner", "heralded photon W(0) = -1/pi"],
    "measure.kraken_noise": ["KRAKEN inversion vs known density matrix", "RABBITT classical contrast closed form"],
    "expdata.likelihood": ["crosscheck.test_bayes_factor_three_routes", "coverage of Wald and profile intervals"],
    "expdata.tomography_mle": ["crosscheck.test_homodyne_mle_recovers_known_state", "rank-1 compressed sensing infidelity"],
    "bsv_source.polarization": ["Stokes NRF = 1 - eta and log-negativity 2r/ln2 closed forms (iskhakov2012)", "crosscheck.test_stokes_witness_vs_gaussian_core", "Stokes NRF closed form 1 - eta and the coherent-beam limit (iskhakov2012)", "log-negativity against the two-mode-squeezed closed form"],
    "bsv_source.heralded": ["conditional Fano limits F(1) = 0 and F(0) = 1, loss bound (iskhakov2016)", "crosscheck.test_stokes_witness_vs_gaussian_core", "F = 1 - eta_h closed form and the noise-reduction conversion (iskhakov2016)", "round trip between the Fano factor and the heralding efficiency"],
    "bsv_source.geometries": ["dispersionless two-crystal identity and aperture mode counting (perez2015)", "mode number against the Schmidt solver", "crosscheck.test_source_geometries_against_the_mode_solver", "aperture closed form (perez2015)"],
    "gaussian_multimode.degeneracy": ["crosscheck.test_twin_beam_degeneracy_two_routes", "multiplicity closed forms and arm localization (horoshko2019)"],
    "bsv_source.heavy_tail": ["crosscheck.test_heavy_tail_sampler_vs_closed_form_law", "truncated moments vs quadrature and the Hill round trip (manceau2019)", "quadrature guard raises for indefinite moments"],
    "bsv_source.time_ordering": ["crosscheck.test_magnus_series_converges_to_the_time_ordered_solution", "commuting-generator limit and linear ratio growth (thekkadath2024)"],
    "bsv_source.gain_dependent": ["crosscheck.test_gain_dependent_modes_vs_high_gain_pdc (independent representations)", "low-gain closed form and separable-source identity (sharapova2020)", "Bogoliubov identity UU*-VV*=1"],
    "bsv_source.high_gain": ["separable JSA -> single squeezer r = gain", "low-gain K equals SVD Schmidt number"],
    "photonic_time_crystal.general_floquet": ["crosscheck.test_lumped_vs_continuous_lyapunov", "Mathieu monodromy vs Floquet-Bogoliubov (identity vii)"],
    "structured_light.spatial_gaussian": ["balanced-superposition OAM weights C(q,k)^2", "Stokes closed forms"],
    "su11_interferometer": ["crosscheck.test_qfi_autodiff_vs_finite_difference", "manceau2017 inference check"],
    "applications.communication": ["crosscheck.test_qkd_protocols_consistent", "Laudenbach closed forms"],
    "applications.qkd_finite_size": ["crosscheck.test_qkd_protocols_consistent", "asymptotic limit equals gaussian_key_rate"],
    "kerr_bsv": ["photon statistics invariant under Kerr", "component squeezing vs absorption channel"],
    "resonant_hhg_entangler": ["rank-one pair matrix analytic", "multipath one-slice equals base construction (identity iv)"],
    "media.quantum_material": ["bicircular dynamical-symmetry selection rule (prabhu2026)", "helicity alternation closed form", "vector propagator reduces to the scalar propagator for a linear field"],
    "semiclassical.qadk": ["closed-form intensity moments (2n-1)!!, n!, Gamma(k+n)/(Gamma(k) k^n) (jiang2026)", "coherent driver boost = 1", "Gauss-Laguerre vs stratified quadrature of the ADK average"],
    "applications.nanotip": ["coherent cutoff equals the classical 10 U_p + 0.54 I_p (heimerl2025)", "post-selected bins recover the classical cutoff of the selected amplitude"],
    "propagation.quantum_medium": ["crosscheck.test_quantum_medium_vs_mean_field_backaction", "channel-composition closed form (riveradean2026)", "coherent-driver identity (purity 1)", "Constant formula for one node of fixed ionization (riveradean2026)"],
    "theory.correlated_emitters": ["crosscheck.test_correlated_emitters_vs_coherence_law", "undiluted limit at unit correlation (pizzi2023)"],
    "theory.floquet": ["zero-field identity with the static spectrum and propagator unitarity (lange2024noninteger)"],
    "measure.electronic": ["Johnson and shot-noise limits, zero-point residue, added-noise cancellation (farley2025)"],
    "theory.cavity_ull": ["crosscheck.test_cavity_closed_limit_vs_free_space", "no-fluctuation coherent limit (topology_statistics2026_cavity)"],
    "hhg_click_statistics.topology": ["counting closed forms and the winding identity (topology_statistics2026)", "diagnostic scan reports flags, not a discrimination claim"],
    "theory.hubbard_correlation": ["crosscheck.test_hubbard_free_limit_vs_shared_gaussian_builder", "uncorrelated closed-shell limit is exactly coherent (lange2024correlation)", "shared moment convention with the Slater-determinant route"],
    "qhhg.cutoff_fluctuations": ["crosscheck.test_cutoff_variance_sampled_vs_linear_transduction", "Fano closed forms and the coherent reference (cutoff_fluctuations2026)"],
    "qhhg.hierarchy": ["crosscheck.test_hierarchy_routes_agree_on_one_problem", "Markov closed form and decision-table completeness (lange2025hierarchy)"],
    "hhg_click_statistics.antibunching": ["crosscheck.test_antibunching_moment_and_distribution_routes", "Fock and loss closed forms (stammer2026_antibunching)", "agreement with the Gaussian route on an amplitude-squeezed state, which is sub-Poissonian without being non-Gaussian"],
    "qhhg.fock_sfa": ["crosscheck.test_fock_exact_vs_expansion_and_ensemble", "classical limit and product-state identity (gorlach2020)", "weighted truncation residual reported on every call"],
    "qhhg.fluctuation_operator": ["crosscheck.test_fluctuation_expansion_vs_husimi_ensemble", "coherent limit and linear-response inheritance closed forms (liu2026)", "moment ordering closed forms"],
    "media.finite_chain": ["crosscheck.test_ssh_periodic_chain_vs_kspace_rice_mele (independent engines, per-cell currents within 15 %)", "winding/edge-state/gap closed forms (lange2026ssh)"],
    "qed.current_correlation": ["single-electron limit has no connected part (coherent state, closed form)", "coherent-driven classical source equals the displacement picture", "uncertainty principle restored by minimal noise (flagged)"],
    "applications.forbidden_harmonics": ["crosscheck.test_forbidden_harmonics_sampling_vs_linear_response", "activated-part g2 = 3 (chi-square with one degree of freedom)"],
}


def uncovered_engines():
    return [m for m in ENGINE_MODULES if not CROSSCHECKS.get(m)]
