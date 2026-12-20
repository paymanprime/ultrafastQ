# SPDX-License-Identifier: MIT
"""The records of the long computations: the library's runs on a cluster (Princeton Della) and on a GPU, by topic.

Twelve sets of runs, each returned on its date and run with the library version it names, compute the checks of
thirty-one topic records. A set's module (``long_runs.<set>``) computes its checks from the set's packaged analysis
(``benchmarks/data/long_runs/<date>_<set>.json``, written by ``docs/long_runs/<date>_<set>/analysis.py`` from the
returned outputs); a topic record collects its checks from every set that holds one, in the order of the sets' dates.
The measures, checks and tolerances of each set were stated before its runs, in its specification
(``docs/long_runs/<date>_<set>/specification.md``, kept as it was issued), unless a check's ``parameter_source`` says
otherwise. Registered with the method records (``benchmarks.records_methods`` calls :func:`register`).
"""
from __future__ import annotations

import functools
import importlib
from typing import Callable

from ..datasets import BenchmarkDataset, _register
from ..validation import ValidationResult

__all__ = ["SETS", "TOPIC_SETS", "TOPIC_VALIDATORS", "register", "set_checks"]

#: the sets of runs, in the order of their dates: name -> (date returned, the code that ran them, what they computed)
SETS: dict[str, tuple[str, str, str]] = {
    "qprop_noble_gases": ("2026-10-03", "Qprop 3.2 through ultrafastq 2.4.44", "Qprop 3.2 ensembles of 3D hydrogen and the Tong-Lin argon atom in 3D"),
    "native_tdse3d": ("2026-10-09", "ultrafastq 2.8.2", "the native 3D TDSE of hydrogen, argon and xenon, calibrated rates, unbiased "
                                             "clamp factors, the windowed kernel, the propagated driver and the (r, z, t) level"),
    "bunching_photoelectrons": ("2026-10-10", "ultrafastq 2.12.9", "the photon statistics of argon's harmonics in 3D, argon's 3D "
                                                        "photoelectrons, ZnO's zone average, tilted and two-colour H2+"),
    "qrs_scid_gpu": ("2026-10-14", "ultrafastq 2.20.0", "the quantitative rescattering theory against 3D harmonics, argon's plateau with "
                                             "the Coulomb tail, SCID-TDSE, the engine harness on a GPU"),
    "headroom_replicas": ("2026-10-15", "ultrafastq 2.15.1", "the 3D runs again with the output sampled by the headroom, replicas of "
                                                  "the 3D ensembles, argon at 1600 nm, the reproduction on the cluster"),
    "bunching_400_samples": ("2026-10-15", "ultrafastq 2.16.0", "argon's harmonic statistics in 3D at 400 output samples per cycle, the "
                                                     "plateau to 0.8 I_sat, tilted H2+ in full pulses, even harmonics"),
    "converged_plateau": ("2026-10-22", "ultrafastq 2.22.0", "argon's plateau on converged grids, xenon's second replica, the 1D clamp "
                                                  "factor, 784 driver photons, eight hydrogen replicas"),
    "tdcis_uppe_orbits": ("2026-10-22", "ultrafastq 2.22.0", "TDCIS and RMT, the 3D kernel, the UPPE against Luna.jl, Coulomb orbits, "
                                                  "the attoclock, 3D response tables, hBN excitons, tilted H2+"),
    "xenon_rmt_absorbers": ("2026-10-31", "ultrafastq 2.24.0", "xenon's strong-field TDCIS against RMT, the absorbers and the surface, "
                                                    "xenon's replicas 3 and 4, the strong nodes, the exact (r, z, t) reading"),
    "independent_codes": ("2026-11-03", "ultrafastq 2.25.0", "tRecX, Octopus and SALMON, the photon-momentum share, TDCASSCF, the "
                                                  "emulators, the matrix-product source, Maxwell-Bloch gain, silane's excited states"),
    "convergence_partners": ("2026-11-29", "ultrafastq 3.1.3", "the convergence partners of the 3D TDSE, the many-electron methods and "
                                                     "the expansion routes, independent codes at tighter settings, level 2 on the cluster"),
    "ladder_and_tddft_ground_states": ("2026-12-13", "ultrafastq 3.2.0", "the TD-CASSCF ladder of helium to CAS(2,9) with the step on "
                                                               "the resolved modes, the ground states of neon and argon with Octopus "
                                                               "and SALMON at four grid spacings"),
}

#: the sets that hold the checks of each topic record, by date
TOPIC_SETS: dict[str, tuple[str, ...]] = {
    "tdse3d_saturation": ("qprop_noble_gases", "native_tdse3d", "headroom_replicas"),
    "tdse3d_against_qprop": ("native_tdse3d", "qrs_scid_gpu", "headroom_replicas", "xenon_rmt_absorbers", "convergence_partners"),
    "tdse3d_against_scid": ("qrs_scid_gpu",),
    "tdse3d_clamp_factor": ("qprop_noble_gases", "native_tdse3d", "headroom_replicas", "converged_plateau",
                            "xenon_rmt_absorbers", "convergence_partners"),
    "clamp_factor_estimators": ("native_tdse3d", "headroom_replicas", "converged_plateau", "convergence_partners"),
    "qed_expansion_routes": ("native_tdse3d", "headroom_replicas", "converged_plateau", "xenon_rmt_absorbers", "convergence_partners"),
    "macroscopic_rzt": ("native_tdse3d", "headroom_replicas", "xenon_rmt_absorbers"),
    "quantum_driver_bunching": ("bunching_photoelectrons", "headroom_replicas", "bunching_400_samples"),
    "photoelectron_plateau_3d": ("bunching_photoelectrons", "qrs_scid_gpu", "bunching_400_samples", "converged_plateau",
                                 "xenon_rmt_absorbers", "convergence_partners"),
    "solid_zone_average": ("bunching_photoelectrons",),
    "two_centre_minimum_3d": ("bunching_photoelectrons", "bunching_400_samples", "tdcis_uppe_orbits"),
    "two_colour_even_harmonics": ("bunching_photoelectrons", "bunching_400_samples"),
    "reproduction_at_scale": ("qrs_scid_gpu", "headroom_replicas", "converged_plateau", "xenon_rmt_absorbers", "convergence_partners"),
    "qrs_against_3d": ("qrs_scid_gpu",),
    "tdcis_xenon_hhg": ("tdcis_uppe_orbits", "xenon_rmt_absorbers", "independent_codes", "convergence_partners"),
    "tdcis_argon_channels": ("tdcis_uppe_orbits", "xenon_rmt_absorbers"),
    "atomic_kernel_3d": ("tdcis_uppe_orbits",),
    "uppe_against_luna": ("tdcis_uppe_orbits", "xenon_rmt_absorbers", "convergence_partners"),
    "coulomb_orbits_against_3d": ("tdcis_uppe_orbits",),
    "attoclock_3d": ("tdcis_uppe_orbits",),
    "response_tables_3d": ("tdcis_uppe_orbits",),
    "hbn_excitons": ("tdcis_uppe_orbits",),
    "molecular_channels_against_trecx": ("independent_codes", "convergence_partners"),
    "tddft_lines": ("independent_codes", "convergence_partners", "ladder_and_tddft_ground_states"),
    "photon_momentum_share": ("independent_codes",),
    "tdcasscf_ladder": ("independent_codes", "convergence_partners", "ladder_and_tddft_ground_states"),
    "emulators_at_scale": ("independent_codes",),
    "mps_bond_dimension": ("independent_codes",),
    "maxwell_bloch_gain": ("independent_codes",),
    "silane_vibronic_coherence": ("independent_codes", "convergence_partners"),
    "records_at_scale": ("convergence_partners",),
}


def _where(*sets: str) -> str:
    return "; ".join(f"docs/long_runs/{SETS[s][0]}_{s}" for s in sets)


def _ran(*sets: str) -> str:
    return "; ".join(f"{SETS[s][1]}, returned {SETS[s][0]}" for s in sets)


def _q(value, unit, confidence, note) -> dict:
    return {"value": value, "unit": unit, "confidence": confidence, "note": note}


def _dataset(key: str, paper: str, platform: str, quantities: dict, missing: list | None = None) -> None:
    sets = TOPIC_SETS[key]
    _register(BenchmarkDataset(key=key, library_record=True, paper=paper, year=2026, reference=_where(*sets), doi="",
                               platform=f"runs on a cluster ({_ran(*sets)}) {platform}",
                               quantities=quantities, missing_for_quantitative=list(missing or [])))


_dataset("tdse3d_saturation",
         "The saturation intensities of the 3D atoms (hydrogen, argon, xenon) and the rate maps calibrated on them",
         "against Qprop 3.2, the PPT rates and the measured ionization potentials",
         {"argon_I_sat_3d": _q(4.12e14, "W/cm^2", "headline", "native 3D TDSE, Tong-Lin potential, closed 3p shell, length "
                               "gauge; 8-cycle sin^2 pulse at 800 nm, 90 % depletion; 1.31 times the PPT p-shell rate's"),
          "xenon_I_sat_3d": _q(1.42e14, "W/cm^2", "headline", "the same for the closed 5p shell; 1.21 times the PPT p-shell "
                               "rate's"),
          "argon_I_sat_3d_1600nm": _q(3.05e14, "W/cm^2", "headline", "13-cycle sin^2 pulse at 1600 nm; the calibrated 800 nm "
                                      "map predicts it within 1.1 %")})
_dataset("tdse3d_against_qprop",
         "The native 3D TDSE against Qprop 3.2: saturation, spectra, ensembles, photoelectrons and absorbers",
         "against Qprop 3.2 run on the same cluster (an independent code)",
         {"argon_1600nm_code_difference_db": _q(1.10, "dB", "approximate", "argon at 1600 nm and 1.2e14 W/cm^2, the largest "
                                                "code-to-code rms over the plateau, unchanged by an absorber twice as wide")})
_dataset("tdse3d_against_scid",
         "The native 3D TDSE against SCID-TDSE at four intensities",
         "against SCID-TDSE (commit 4efacf32) run on the same cluster (an independent code)",
         {"scid_native_rms_db": _q(0.074, "dB", "headline", "the largest rms difference of the harmonic spectra over H9-N_c "
                                   "at 1-2.5e14 W/cm^2")})
_dataset("tdse3d_clamp_factor",
         "The clamp factor of the 3D atoms: importance-sampled ensembles, their replicas and the strong nodes",
         "against Qprop 3.2, the single-mode models and the certificate policy's tolerances",
         {"hydrogen_clamp_factor_qprop": _q(1.272, "", "headline", "3D hydrogen (Qprop), importance-stratified nodes, level "
                                            "91.4 at 0.35 and 0.5 I_sat"),
          "hydrogen_clamp_factor_replicas": _q(1.250, "", "headline", "the median of eight replicas of 64 importance-sampled "
                                               "shots per mean, 1.21-1.32; the level spreads by 5.6 orders"),
          "xenon_3d_level_replicas_3_4": _q(39.75, "harmonic order", "headline", "the mean of replicas 3 and 4 (96 "
                                            "importance-sampled shots per mean), H39.625 and H39.875: certified to one "
                                            "order; c = 1.478 and 1.492")},
         ["argon's 3D clamp factor (its ensemble ends are the floors of its fully depleted shots)"])
_dataset("clamp_factor_estimators",
         "The clamp factor of the models: node quadrature, unbiased estimators, end measures, long pulses and the CEP",
         "against the library's local models and the stated uncertainty of the clamp factor",
         {"tdse1d_unbiased_c": _q(1.209, "", "headline", "the 1D TDSE with I_sat at 90 % ground-state depletion, 16-84 % "
                                  "[1.203, 1.216]")})
_dataset("qed_expansion_routes",
         "The expansion routes and the Fock certificate against the exact electron-photon solution, 109 to 784 photons",
         "against the exact single-mode electron-photon solution (qedhhg.SingleModeQED)",
         {"h3_h5_deviation_784_photons": _q(0.049, "", "approximate", "the largest relative deviation of the order-zero "
                                            "Wigner route at H3-H5 with 784 driver photons")},
         ["the comparison in a converged box (doubling it moves the exact amplitudes by 3-387 %)"])
_dataset("macroscopic_rzt",
         "The (r, z, t) level of a gas jet, the propagated driver and the peak-intensity model",
         "against the library's peak-intensity model",
         {"rzt_bsv_end_exact_reading": _q(55.0, "harmonic order", "headline", "the (r, z, t) end of 64 single-mode BSV shots "
                                          "with the exact source reading, against the peak-intensity model's H43")})
_dataset("quantum_driver_bunching",
         "The photon statistics of a single atom's harmonics under BSV: the 1D TDSE and the SFA against the 3D TDSE",
         "against the library's 1D TDSE and SFA on the same driver samples",
         {"argon_3d_g2_high_orders_max": _q(5.98, "", "headline", "the largest g2 at H9-H25 of argon in 3D under single-mode "
                                            "BSV at 2.13e14 W/cm^2 (16 samples, at least 400 output samples per cycle); the "
                                            "undepleted SFA gives at least 22.7")})
_dataset("photoelectron_plateau_3d",
         "Argon's 3D photoelectron plateau: its end against the cutoff law, its height against the SFA, gauges, grids, "
         "surfaces and absorbers",
         "against the cutoff law, the SFA with depletion, the QRS-corrected SFA and the stated tolerances",
         {"argon_3d_plateau_end_deviation_x0p7": _q(-0.079, "", "headline", "the converged 3D plateau end at 0.7 x 4.25e14 "
                                                    "W/cm^2 against 10.007 Up + 0.538 Ip (-7.2 % against the SFA with "
                                                    "depletion)"),
          "argon_plateau_coulomb_factor": _q(8.6, "", "headline", "3D (the tail cut at 20 a.u.) over SFA x QRS at 0.35 x "
                                             "4.25e14 W/cm^2 on the converged grid; 7.0 and 5.5 at 0.5 and 0.7")},
         ["hydrogen's 3D end at 2.8 I_sat (the fully depleted shot has no 2.5-decade end to 34 Up)",
          "a surface-independent 3D end at 1.4 I_sat (R = 20 and 30 differ by 0.64 decades)"])
_dataset("solid_zone_average",
         "ZnO's breakdown field and the interband share of the shots beyond it, zone-averaged",
         "against the library's line model and Ghimire et al., Nat. Phys. 7, 138 (2011)",
         {"zno_interband_share_beyond_breakdown": _q(0.739, "", "headline", "Gamma-M, 3.25 um, single-mode BSV at 0.2 I_bd "
                                                     "(breakdown at n_c), zone-averaged spectra of 25 transverse lines; 0.44 "
                                                     "and 0.13 at the same mean with breakdown at 3 n_c and 10 n_c")})
_dataset("two_centre_minimum_3d",
         "The two-centre minimum of aligned and tilted H2+ in 3D",
         "against the two-centre bracket and the QRS minimum",
         {})
_dataset("two_colour_even_harmonics",
         "The even harmonics of aligned H2+ under a weak 2 omega field, and the registered prediction 877f0f4a",
         "against the registered prediction and the stated measure",
         {"h2plus_noise_even_harmonic": _q(1.135e-2, "", "headline", "H30 over sqrt(H29 H31) per eps^2 at relative intensity "
                                           "1e-4 (40-cycle runs, 17.8 % relative uncertainty); prediction 877f0f4a "
                                           "registered 2.49e-3")})
_dataset("reproduction_at_scale",
         "The reproduction (level 2), the containers, the workflows and the batched kernels on a cluster, and the engines "
         "on a GPU",
         "against the stored results and the node's CPU",
         {"gpu_speedup_krylov": _q(74.1, "", "approximate", "the fixed Krylov step (n = 1e6) on a full A100 against its node's "
                                   "CPU")})
_dataset("qrs_against_3d",
         "The quantitative rescattering theory against the 3D harmonics of helium and argon",
         "against the native 3D TDSE",
         {"qrs_harmonics_worst_db": _q(4.57, "dB", "headline", "the largest rms of the seven usable configurations (He and "
                                       "Ar, 800 and 1600 nm), QRS-corrected SFA against the native 3D TDSE; tolerance 3 dB")})
_dataset("tdcis_xenon_hhg",
         "Strong-field TDCIS of xenon, its giant-resonance enhancement and its comparison with RMT",
         "against RMT (an independent code) and the published enhancement (Pabst and Santra 2013)",
         {"rmt_tdcis_hhg_rms_db": _q(6.0, "dB", "headline", "RMT against TDCIS with interchannel coupling: the rms of the dB "
                                     "difference of the length-form harmonic yields over 30-150 eV after the mean (-8.9 dB), "
                                     "xenon at 1.69 um (tolerance 3 dB)")},
         ["RMT against TDCIS with converged partners in both codes (TDCIS's energy cutoff moves its 90-110 eV yield by "
          "2.6 dB; RMT's run has no partner)", "RMT's semi-relativistic argon (R-matrix I)"])
_dataset("tdcis_argon_channels",
         "The channel-resolved TDCIS of argon",
         "against probability conservation and the stated partners",
         {})
_dataset("atomic_kernel_3d",
         "The 3D atomic kernel of the quantum-optical source, converged in l_max",
         "against its own partners",
         {})
_dataset("uppe_against_luna",
         "The UPPE against Luna.jl, and its envelope limit",
         "against Luna.jl v0.6.2 (an independent code)",
         {"luna_dI_rtol_1e10": _q(1.40e-4, "", "approximate", "the largest relative difference of the on-axis peak intensity, "
                                  "the library's UPPE against Luna.jl at rtol 1e-10 over three cases (2e-4 stated; at rtol "
                                  "1e-9: 3.1e-4)")},
         ["Luna.jl's convergence at rtol 1e-10 (a 1e-11 partner)"])
_dataset("coulomb_orbits_against_3d",
         "Coulomb-corrected orbits against the full-Coulomb 3D TDSE of hydrogen and eTraj.jl",
         "against the full-Coulomb 3D TDSE and eTraj.jl v1.0.0 (an independent code)",
         {"orbits_full_tail_hellinger": _q(0.230, "", "headline", "quantum orbits against the full-Coulomb 3D TDSE of hydrogen "
                                           "(tolerance 0.2)")})
_dataset("attoclock_3d",
         "The attoclock of the 3D TDSE of hydrogen",
         "documented against the orbit model",
         {})
_dataset("response_tables_3d",
         "3D response tables on held-out intensities",
         "against the tables' own error estimate",
         {})
_dataset("hbn_excitons",
         "The excitonic SBE of hBN against the plain SBE",
         "documented with its partners",
         {})
_dataset("molecular_channels_against_trecx",
         "The library's molecular channels (He, N2, CO) and their comparison with tRecX",
         "against tRecX, built on the same cluster",
         {},
         ["tRecX's haCC runs of He, N2 and CO (COLUMBUS data on request from the developers)"])
_dataset("tddft_lines",
         "The TDDFT runners for Octopus and SALMON",
         "with Octopus 15.1 and SALMON 2.2.2 built on the same cluster",
         {"octopus_neon_2p_level": _q(-0.497307, "hartree", "headline", "the outer p level of neon's ground state at a spacing of "
                                      "0.15 bohr (the local-density approximation of Perdew and Zunger, the PseudoDojo "
                                      "pseudopotential): 6e-5 hartree from the all-electron level the pseudopotential was fitted to"),
          "octopus_argon_3p_level": _q(-0.381667, "hartree", "headline", "the same for argon: 4e-5 hartree from the all-electron "
                                       "level"),
          "salmon_minus_octopus_p_level": _q(0.0102, "hartree", "headline", "neon at spacings of 0.3 to 0.15 bohr (argon: 0.042 to "
                                             "0.043): SALMON 2.2.2 takes a psp8 file's local potential as zero beyond its table")},
         ["SALMON's ground states with the pseudopotential table continued by the Coulomb tail (the runner's present inputs), "
          "and then the two codes' kicks"])
_dataset("photon_momentum_share",
         "The photon-momentum share of the photoelectrons beyond the dipole approximation, 3D TDSE against the SFA",
         "against the momentum balance and the nondipole SFA",
         {"nondipole_share_3d_800nm_1e14": _q(0.0319, "", "headline", "the photoelectron's share of I_p/c beyond its kinetic "
                                              "share, hydrogen, 800 nm, 1e14 W/cm^2, four-cycle sin^2 pulse, l_max 80 "
                                              "(extrapolated in 1/t; l_max 60: 0.0329; the nondipole SFA: 0.224)")})
_dataset("tdcasscf_ladder",
         "The TDCASSCF ladder of helium in a strong field",
         "against the variational principle and the stated tolerances",
         {"cas_2_5_against_cas_2_9_db": _q(2.01, "dB", "headline", "the rms difference of the harmonics H3-H13 between CAS(2,5) and "
                                           "CAS(2,9), each converged in the time step; 4.7 dB at H9 and 0.66 dB over the other five"),
          "cas_2_9_energy": _q(-2.900051, "hartree", "headline", "the ground state of CAS(2,9) on the grid of the runs, 3.7 "
                               "millihartree above the exact energy (CAS(2,5): -2.897674)")},
         ["an active space beyond CAS(2,9): the harmonics move by 2.0 dB from CAS(2,5) to CAS(2,9) (CAS(2,9) at dt = 0.025 a.u. "
          "took 275 hours on one core)"])
_dataset("emulators_at_scale",
         "The emulators of the 3D ionization and harmonic yields against the direct quadrature",
         "against the direct quadrature of the 3D TDSE",
         {})
_dataset("mps_bond_dimension",
         "The bond-dimension convergence of the matrix-product source on long time-bin chains",
         "against its own partners",
         {})
_dataset("maxwell_bloch_gain",
         "Stochastic Maxwell-Bloch against the exact cascade, and gain narrowing, saturation broadening and the output "
         "duration in a pumped X-ray laser",
         "against the exact cascaded master equation and predictions stated before the runs",
         {"maxwell_bloch_cascade_photons_excess": _q(0.075, "", "headline", "the Hermitian noise's photons over the exact "
                                                     "cascade's, 7 emitters (4-7 emitters: 5.2-7.5 %; the phenomenological "
                                                     "noise 60-71 %)")})
_dataset("silane_vibronic_coherence",
         "The B-C electronic coherence of neutral silane's excited states from EOM-CCSD, and its vibronic decoherence",
         "against Matselyukh et al., Nat. Phys. 18, 1206 (2022) and predictions stated before the runs",
         {"sih4_bc_beat_avtz": _q(1.458, "fs", "approximate", "the B-C beat at the equilibrium, EOM-CCSD/aug-cc-pVTZ "
                                  "(aug-cc-pVDZ: 1.310 fs; measured 1.31-1.39 fs, Matselyukh et al. 2022)")})

_dataset("records_at_scale",
         "Records of the workstation at the settings of a cluster: krypton's ionic coherence, argon's Bell test, the chain "
         "of modes and the squeezed driver",
         "against their partners in the angular-momentum cutoff, the energy cutoff, the Fock cutoff and the time step, and "
         "against de la Pena et al. (2025) at the reference's settings",
         {"krypton_coherence_l_max_18": _q(0.652, "", "approximate", "the degree of coherence of krypton's ion at 1.5e14 W/cm^2 "
                                           "by TDCIS at l_max 18 (0.667 at l_max 14; focal average 0.663; measured 0.63)"),
          "argon_chsh_l_max_14": _q(2.734, "", "headline", "the largest CHSH value of argon's Bell test by circular-field TDCIS, "
                                    "converged to 0.0015 between l_max 12 and 14"),
          "squeezed_plateau_ratio": _q(1.93, "", "approximate", "the plateau's yield ratio (H13-H29) between the phase-squeezing "
                                       "strengths 5 and 1 at the settings of de la Pena et al., converged in the time step")})


@functools.lru_cache(maxsize=None)
def _set_module(name: str):
    return importlib.import_module(f"{__name__}.{name}")


def set_checks(name: str) -> list[ValidationResult]:
    """The checks a set of runs computes (every topic's), in the order its module computes them."""
    return list(_set_module(name).checks())


def _topic_validator(topic: str) -> Callable[[], list[ValidationResult]]:
    def validator() -> list[ValidationResult]:
        return [r for s in TOPIC_SETS[topic] for r in set_checks(s) if r.benchmark == topic]
    validator.__name__ = validator.__qualname__ = f"{topic}_validator"
    validator.__doc__ = f"The checks of the topic record {topic}, from the sets {', '.join(TOPIC_SETS[topic])}."
    return validator


#: the validator of each topic record
TOPIC_VALIDATORS: dict[str, Callable[[], list[ValidationResult]]] = {t: _topic_validator(t) for t in TOPIC_SETS}


def register(validators: dict, meta: dict) -> None:
    """Add the topic records of the long runs, with the metadata of their checks."""
    validators.update(TOPIC_VALIDATORS)
    for s in SETS:
        meta.update(_set_module(s).META)
