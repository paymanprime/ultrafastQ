# SPDX-License-Identifier: MIT
"""Presets: scenarios of published experiments.

Every preset is built from what the library records about the experiment: the benchmark record
(:func:`ultrafastq.benchmarks.get_benchmark`), the reference's module constants (for example
``qhhg.bsv_solid_hhg.RASPUTNYI``), or the published Source Data in ``docs/data``. Every field carries a note:
* ``stated: <where>`` — the paper's value as the library records it;
* ``derived: <how>`` — computed from stated values;
* ``assumption: <what>`` — a modelling choice, named;
* ``unstated`` — not in the paper as the library records it. The field holds ``UNSTATED``, and
  :meth:`Scenario.unstated` lists it; a question will not run on the template until it is set with
  :meth:`Scenario.with_`.

Nothing is guessed: a value that the records do not state is unstated, even when a typical number is known.
"""
from __future__ import annotations

from . import UNSTATED, DetectorSpec, DriverSpec, MediumSpec, Scenario, TargetSpec, register_preset  # noqa: F401

_RAS = "qhhg.bsv_solid_hhg.RASPUTNYI (from the paper)"
#: the carrier-envelope phase of a driver that the record does not state: BSV has no defined phase, so its 0 is a
#: convention; a coherent driver has one, and its 0 is an assumption
_CEP0_BSV = "assumption: 0 (the carrier-envelope phase is not stated; BSV has no defined phase)"
_CEP0 = "assumption: 0 (the carrier-envelope phase is not stated)"


def _rasputnyi_driver(mean_intensity):
    from ..qhhg.bsv_solid_hhg import RASPUTNYI
    return DriverSpec.from_fwhm("bsv", mean_intensity, RASPUTNYI["bsv_duration_fs"], wavelength_nm=RASPUTNYI["wavelength_nm"],
                                n_modes=1, statistics="degenerate")


def _rasputnyi_ln():
    from ..qhhg.bsv_solid_hhg import RASPUTNYI
    return Scenario(_rasputnyi_driver(0.69e12),
                    TargetSpec("material", "Mg:LiNbO3 (x-cut)", "phenomenological",
                               {"thickness_um": RASPUTNYI["ln_thickness_um"], "band_gap_ev": RASPUTNYI["ln_gap_ev"]}),
                    MediumSpec("film", {"thickness_um": RASPUTNYI["ln_thickness_um"]}), None,
                    {"harmonic_orders": tuple(RASPUTNYI["harmonics_ln"]), "coherent_reference_fwhm_fs": RASPUTNYI["coherent_duration_fs"],
                     "mean_photons_per_pulse": RASPUTNYI["mean_photons"], "max_photons_per_pulse": RASPUTNYI["max_photons"],
                     "spot_um": RASPUTNYI["spot_um"], "damage_intensity_wcm2": RASPUTNYI["damage_intensity_tw_cm2"] * 1e12,
                     "coherent_exponents": tuple(RASPUTNYI["exponents_ln_coherent"][q] for q in RASPUTNYI["harmonics_ln"]),
                     "measured_enhancement": tuple(RASPUTNYI["enhancement_s2c"][q] for q in RASPUTNYI["harmonics_ln"]),
                     "enhancement_intensity_wcm2": RASPUTNYI["enhancement_s2c_intensity_tw_cm2"] * 1e12,
                     "shot_exponents": tuple(RASPUTNYI["exponents_ln_bsv_shots"][q] for q in RASPUTNYI["harmonics_ln"]),
                     "shot_intensity_range_wcm2": tuple(x * 1e12 for x in RASPUTNYI["shot_intensity_range_ln_tw_cm2"])},
                    label="Rasputnyi et al. 2024: single-mode BSV HHG in 6 um x-cut Mg:LN")


def _rasputnyi_asi():
    from ..qhhg.bsv_solid_hhg import RASPUTNYI
    return Scenario(_rasputnyi_driver(UNSTATED),
                    TargetSpec("material", "a-Si", "phenomenological", {"thickness_um": RASPUTNYI["asi_thickness_um"], "band_gap_ev": UNSTATED}),
                    MediumSpec("film", {"thickness_um": RASPUTNYI["asi_thickness_um"]}), None,
                    {"harmonic_orders": tuple(RASPUTNYI["harmonics_asi"]), "coherent_reference_fwhm_fs": RASPUTNYI["coherent_duration_fs"],
                     "coherent_exponents": (RASPUTNYI["exponent_asi_h5_coherent"], RASPUTNYI["exponent_asi_h7_coherent"]),
                     "shot_exponents": tuple(RASPUTNYI["exponents_asi_bsv_shots"][q] for q in RASPUTNYI["harmonics_asi"]),
                     "shot_intensity_range_wcm2": tuple(x * 1e12 for x in RASPUTNYI["shot_intensity_range_asi_tw_cm2"])},
                    label="Rasputnyi et al. 2024: single-mode BSV HHG in 1 um amorphous silicon")


_DRIVER_RAS = {
    "driver.kind": "stated: single-mode BSV, g2 = 3 (record rasputnyi2024: driver_g2)",
    "driver.params.n_modes": "stated: single spatiotemporal mode (record rasputnyi2024: platform)",
    "driver.params.statistics": "stated: degenerate single-beam BSV (g2 = 3)",
    "driver.omega_au": f"stated: 1.6 um ({_RAS})",
    "driver.n_cycles": f"derived: 25 fs ({_RAS}) taken as the intensity FWHM of a sin^2 envelope (assumption: the envelope shape)",
    "driver.cep": _CEP0_BSV,
}
register_preset("rasputnyi2024-LN", _rasputnyi_ln, reference="Rasputnyi et al., Nat. Phys. 20, 1960 (2024)", notes={
    **_DRIVER_RAS,
    "driver.mean_intensity_wcm2": "stated: 0.69 TW/cm^2, the mean intensity of the enhancement measurement (Supplementary Fig. S2b,c; "
                                  "docs/data/rasputnyi2024/README.md); Fig. 3 scans it",
    "target.kind": "stated: a solid", "target.species": "stated: x-cut Mg:LiNbO3 (record platform)",
    "target.model": "assumption: phenomenological (no band model until)",
    "target.params.thickness_um": "stated: 6 um (record rasputnyi2024: sample_thickness_um)",
    "target.params.band_gap_ev": f"stated: 4.2 eV ({_RAS})",
    "medium.kind": "stated: a thin film (thin by design, record note)", "medium.params.thickness_um": "stated: 6 um",
    "detector": "unstated: harmonic photon numbers per order; the detection parameters are not in the record",
    "conditions.harmonic_orders": f"stated: 4 to 7 ({_RAS})",
    "conditions.coherent_reference_fwhm_fs": f"stated: 70 fs coherent pulses of the same mean intensity ({_RAS})",
    "conditions.mean_photons_per_pulse": f"stated: 2e12 ({_RAS})", "conditions.max_photons_per_pulse": "stated: 2e13 (record: photon_number_span_max)",
    "conditions.spot_um": f"stated: 30 um ({_RAS})", "conditions.damage_intensity_wcm2": f"stated: 3 TW/cm^2 ({_RAS})",
    "conditions.coherent_exponents": "derived: the power-law exponents of the coherent yields of H4-H7, fitted by the library to "
                                     "the Source Data of Fig. 3a-d (docs/data/rasputnyi2024/averaging_test.json)",
    "conditions.measured_enhancement": "stated: BSV over coherent yield of H4-H7 at the same mean intensity (Supplementary Fig. S2c; "
                                       "docs/data/rasputnyi2024)",
    "conditions.enhancement_intensity_wcm2": "stated: 0.69 TW/cm^2, the mean intensity of Supplementary Fig. S2c",
    "conditions.shot_exponents": "derived: the exponents of the shot-resolved BSV yields of H4-H7 below 2 TW/cm^2, fitted by "
                                 "the library to the Source Data of Fig. 3e-h (qhhg.bsv_solid_hhg.RASPUTNYI)",
    "conditions.shot_intensity_range_wcm2": "stated: the shots' peak intensities of Fig. 3e-h (Source Data; "
                                            "docs/data/rasputnyi2024)"})
register_preset("rasputnyi2024-aSi", _rasputnyi_asi, reference="Rasputnyi et al., Nat. Phys. 20, 1960 (2024)", notes={
    **_DRIVER_RAS,
    "driver.mean_intensity_wcm2": "unstated: Fig. 4 scans the mean intensity; no single operating point is recorded",
    "target.kind": "stated: a solid", "target.species": "stated: amorphous silicon (record platform)",
    "target.model": "assumption: phenomenological (no band model until)",
    "target.params.thickness_um": f"stated: 1 um ({_RAS})", "target.params.band_gap_ev": "unstated: not in the record",
    "medium.kind": "stated: a thin film", "medium.params.thickness_um": "stated: 1 um",
    "detector": "unstated: harmonic photon numbers per order; the detection parameters are not in the record",
    "conditions.harmonic_orders": f"stated: 5 and 7 ({_RAS})",
    "conditions.coherent_reference_fwhm_fs": f"stated: 70 fs ({_RAS})",
    "conditions.coherent_exponents": f"stated: 2.8 (H5) and 2.7 (H7), the exponents of the coherent yields ({_RAS})",
    "conditions.shot_exponents": "derived: the exponents of the shot-resolved BSV yields of H5 and H7 below 2 TW/cm^2, fitted "
                                 "by the library to the Source Data of Fig. 4c,d (qhhg.bsv_solid_hhg.RASPUTNYI; the record "
                                 "states 5 for H5)",
    "conditions.shot_intensity_range_wcm2": "stated: the shots' peak intensities of Fig. 4c,d (Source Data; "
                                            "docs/data/rasputnyi2024)"})


def _heimerl2024():
    from ..benchmarks import get_benchmark
    from ..expdata.nanotip_bsv_emission import HEIMERL
    q = get_benchmark("heimerl2024").quantities
    return Scenario(DriverSpec("bsv", UNSTATED, wavelength_nm=HEIMERL["wavelength_nm"], n_cycles=UNSTATED,
                               params={"n_modes": HEIMERL["n_modes"]}),
                    TargetSpec("tip", f"{HEIMERL['tip']} nanotip", "multiphoton", {"nonlinearity_order": int(q["nonlinearity_order"]["value"]),
                                                                                  "work_function_ev": UNSTATED, "enhancement": UNSTATED}),
                    None, None,
                    {"mean_electrons_per_pulse": float(q["mean_electrons"]["value"]),
                     "max_electrons_per_pulse": int(HEIMERL["max_electrons"]),
                     "extreme_threshold_electrons": int(q["extreme_threshold"]["value"]), "comparison": "coherent light of the same mean"},
                    label="Heimerl et al. 2024: multiphoton emission from a tungsten nanotip with BSV")


register_preset("heimerl2024", _heimerl2024, reference="Heimerl et al., Nat. Phys. 20 (2024), 'Multiphoton electron emission with non-classical light'", notes={
    "medium": "stated: a single nanotip, no macroscopic medium",
    "driver.kind": "stated: BSV against coherent light (record platform)",
    "driver.params.n_modes": "stated: 1, the spatially and spectrally filtered BSV of the 0.27-electron measurement, whose "
                             "distribution the paper fits with m = 1 (expdata.nanotip_bsv_emission.HEIMERL; spatially "
                             "multimode light behind a narrow spectral filter fits m = 11 ± 3, Fig. 3b, and unfiltered "
                             "light m = 57 ± 5, Fig. 3d)",
    "driver.params.statistics": "assumption: degenerate BSV (the library's default; not in the record)",
    "driver.mean_intensity_wcm2": "unstated",
    "driver.omega_au": "stated: 1600 nm, the BSV's central wavelength (the coherent comparison: 1550 nm; "
                       "expdata.nanotip_bsv_emission.HEIMERL)", "driver.n_cycles": "unstated",
    "driver.cep": _CEP0_BSV,
    "target.kind": "stated: a metal nanotip", "target.species": "stated: a tungsten needle tip (expdata.nanotip_bsv_emission.HEIMERL)",
    "target.model": "assumption: multiphoton emission (the record's effective order)",
    "target.params.nonlinearity_order": "stated: 4 (record heimerl2024: nonlinearity_order; the paper's fit of the BSV data: "
                                        "4.0 ± 0.3)",
    "target.params.work_function_ev": "unstated", "target.params.enhancement": "unstated",
    "detector": "unstated: electron-number-resolved detection; the library's reproduction fits a multi-hit counter (expdata.electron_statistics)",
    "conditions.mean_electrons_per_pulse": "stated: 0.27 (record heimerl2024: mean_electrons)",
    "conditions.max_electrons_per_pulse": "stated: 65 electrons in one pulse, the paper's headline (expdata.nanotip_bsv_emission.HEIMERL)",
    "conditions.extreme_threshold_electrons": "stated: 30, the benchmark's threshold of an extreme event (record heimerl2024: "
                                              "extreme_threshold); the paper's headline is 65 electrons",
    "conditions.comparison": "stated: record platform"})


#: Heimerl et al. 2025 (arXiv:2503.22464) as the library records it: single-mode BSV ("temporally and spatially
#: single-mode", g2 above 2.8) at 1600 nm, a mean intensity of 3.9e12 W/cm² in an 8 um focus, a field enhancement of
#: 3.4 ± 0.6 at the tungsten apex; the Keldysh parameter spans above 2 to below 0.7 over the shots
#: Heimerl et al. 2025 (arXiv:2503.22464) as the paper states it: the mean BSV intensity the electrons experience at the
#: apex, 3.9e12 W/cm^2, includes the field enhancement; the incident intensity in the focus is that over FE^2, about
#: 3.4e11 W/cm^2. 0.22 electrons were detected per BSV pulse in the shot-resolved data at 21 nJ.
HEIMERL2025 = {"local_mean_intensity_wcm2": 3.9e12, "focus_radius_um": 8.0, "field_enhancement": (3.4, 0.6),
               "n_modes": 1, "wavelength_nm": 1600.0, "mean_electrons_per_pulse": 0.22, "pulse_energy_nj": 21.0}


def _heimerl2025():
    from ..benchmarks import get_benchmark
    from ..utils import intensity_wcm2_to_E0_au
    q = get_benchmark("heimerl2025").quantities
    local = HEIMERL2025["local_mean_intensity_wcm2"]
    fe = HEIMERL2025["field_enhancement"][0]
    incident = float(f"{local / fe ** 2:.3g}")                       # the focus's mean intensity: local / FE^2
    local_vnm = float(intensity_wcm2_to_E0_au(local)) * 514.220674763   # the apex field: FE is in the local intensity
    return Scenario(DriverSpec.from_fwhm("bsv", incident, 25.0, wavelength_nm=HEIMERL2025["wavelength_nm"],
                                         n_modes=HEIMERL2025["n_modes"]),
                    TargetSpec("tip", "tungsten needle tip", "metal_emission",
                               {"work_function_ev": 4.5, "fermi_energy_ev": 9.0, "local_field_vnm": round(local_vnm, 2)}),
                    None, None,
                    {"photons_per_pulse": 1.0e11, "repetition_rate_hz": 1000.0, "pulse_energy_range_nj": tuple(q["pulse_energy_range_nj"]["value"]),
                     "photon_number_resolved": True, "focus_radius_um": HEIMERL2025["focus_radius_um"],
                     "field_enhancement": fe, "local_mean_intensity_wcm2": local,
                     "mean_electrons_per_pulse": HEIMERL2025["mean_electrons_per_pulse"],
                     "observable": "post-selected electron spectra (plateau and cut-off)"},
                    label="Heimerl et al. 2025: strong-field photoemission from a tungsten tip with BSV")


register_preset("heimerl2025", _heimerl2025, reference="Heimerl et al., Nat. Phys. 21, 1899 (2025)", notes={
    "medium": "stated: a single needle tip, no macroscopic medium",
    "driver.kind": "stated: bright squeezed vacuum (record platform)",
    "driver.params.n_modes": "stated: 1, temporally and spatially single-mode BSV, g2 above 2.8 (arXiv:2503.22464; scenario.presets.HEIMERL2025)",
    "driver.params.statistics": "assumption: degenerate BSV (not in the record)",
    "driver.mean_intensity_wcm2": "derived: the incident mean intensity in the 8 um focus, the stated 3.9e12 W/cm^2 at the "
                                  "apex (field enhancement included) over FE^2 = 3.4^2 (both stated; arXiv:2503.22464; "
                                  "scenario.presets.HEIMERL2025)",
    "driver.omega_au": "stated: 1600 nm (record heimerl2025: platform)",
    "driver.n_cycles": "derived: ~25 fs (record platform, approximate) taken as the intensity FWHM of a sin^2 envelope (assumption: the envelope shape)",
    "driver.cep": _CEP0_BSV,
    "target.kind": "stated: a needle tip", "target.species": "stated: tungsten (record platform)",
    "target.model": "assumption: the first-principles emission model of a metal (strong_field.tip_statistics, the library's "
                    "tungsten J(F) curve); the experiment spans the multiphoton (Keldysh parameter above 2) and the "
                    "strong-field regime (below 0.7)",
    "target.params.work_function_ev": "assumption: 4.5 eV, the library's tungsten curve (not in the record)",
    "target.params.fermi_energy_ev": "assumption: 9 eV, the library's tungsten curve (not in the record)",
    "target.params.local_field_vnm": "derived: the field of the stated mean intensity at the apex, 3.9e12 W/cm^2, which includes "
                                     "the field enhancement (arXiv:2503.22464)",
    "target.params.rel_bandwidth_fwhm": "assumption: 0, the kind's default (the J(F) curve of one frequency; the record states no "
                                        "spectral width, though a 25 fs pulse at 1600 nm has at least 9.4 %, whose curve "
                                        "strong_field.tip_statistics stores at 9 %)",
    "detector": "unstated: per-shot photon-number-resolved electron spectra; the detection parameters are not in the record",
    "conditions.photons_per_pulse": "stated: ~1e11 (record platform, approximate)", "conditions.repetition_rate_hz": "stated: 1 kHz (record platform)",
    "conditions.pulse_energy_range_nj": "stated: 3.2 to 17 nJ (record heimerl2025: pulse_energy_range_nj)",
    "conditions.photon_number_resolved": "stated: record platform",
    "conditions.focus_radius_um": "stated: 8 um (arXiv:2503.22464)", "conditions.field_enhancement": "stated: 3.4 ± 0.6 (arXiv:2503.22464)",
    "conditions.local_mean_intensity_wcm2": "stated: the mean BSV intensity the electrons experience, field enhancement "
                                            "included (arXiv:2503.22464, Fig. 3)",
    "conditions.mean_electrons_per_pulse": "stated: 0.22 electrons detected per BSV pulse in the shot-resolved data at 21 nJ "
                                           "(arXiv:2503.22464)",
    "conditions.observable": "stated: the record's quantities (record heimerl2025: the plateau and the cut-off of the electron spectra "
                             "under post-selection)"})


def _spasibko2017():
    return Scenario(DriverSpec("bsv", UNSTATED, wavelength_nm=1600.0, n_cycles=UNSTATED, params={"n_modes": 1}),
                    TargetSpec("material", "LiNbO3", "perturbative", {"thickness_um": UNSTATED}), None, None,
                    {"harmonic_orders": (2, 3, 4), "repetition_rate_hz": 5000.0, "spectrally_filtered": True,
                     "comparison": "post-selected pseudo-coherent source",
                     "measured_enhancement": (2.86, 13.6, 71.0), "measured_enhancement_sigma": (0.08, 0.8, 6.0),
                     "measured_gn": (2.97, 14.8, 69.0), "measured_gn_sigma": (0.06, 0.6, 2.0),
                     "comparison_gn": (1.01, 1.02, 1.1), "comparison_gn_sigma": (0.002, 0.003, 0.007)},
                    label="Spasibko et al. 2017: SHG, THG and FHG in LiNbO3 from BSV")


register_preset("spasibko2017", _spasibko2017, reference="Spasibko et al., PRL 119, 223603 (2017)", notes={
    "medium": "unstated: the crystal geometry is not in the record",
    "driver.kind": "stated: spectrally filtered BSV (record platform)",
    "driver.params.n_modes": "stated: single mode (record: g2 = 2.97, theory 3)",
    "driver.params.statistics": "stated: degenerate (g2 = 3 single-beam statistics)",
    "driver.mean_intensity_wcm2": "unstated", "driver.omega_au": "stated: 1600 nm (record platform)",
    "driver.n_cycles": "unstated: the pulse duration is not in the record", "driver.cep": _CEP0_BSV,
    "target.kind": "stated: a nonlinear crystal", "target.species": "stated: LiNbO3 (record platform)",
    "target.model": "assumption: perturbative harmonic generation", "target.params.thickness_um": "unstated",
    "detector": "unstated: photon-number correlations of the harmonics; the detection parameters are not in the record",
    "conditions.harmonic_orders": "stated: second, third and fourth harmonics (record platform)",
    "conditions.repetition_rate_hz": "stated: 5 kHz (record platform)", "conditions.spectrally_filtered": "stated: record platform",
    "conditions.comparison": "stated: record platform",
    "conditions.measured_enhancement": "stated: A_BSV/A_ps of SHG, THG and FHG (record spasibko2017: Table I; the FH was generated "
                                       "with a reduced g4 = 69 ± 2)",
    "conditions.measured_enhancement_sigma": "stated: their uncertainties (record spasibko2017)",
    "conditions.measured_gn": "stated: g2, g3, g4 of the BSV that generated each harmonic (record spasibko2017: Methods; "
                              "the fourth harmonic was generated at the reduced g4 = 69 ± 2, the light's g4 at low power "
                              "far from phase matching being 108 ± 9)",
    "conditions.measured_gn_sigma": "stated: their uncertainties (record spasibko2017)",
    "conditions.comparison_gn": "stated: g2, g3, g4 of the post-selected pseudo-coherent source (record spasibko2017: "
                                "Methods)",
    "conditions.comparison_gn_sigma": "stated: their uncertainties (record spasibko2017)"})


def _theidel2024():
    return Scenario(DriverSpec("coherent", UNSTATED, omega_au=UNSTATED, n_cycles=UNSTATED),
                    TargetSpec("material", "semiconductor thin film", "phenomenological", {"thickness_um": UNSTATED, "band_gap_ev": UNSTATED}),
                    None, None, {"detection": "multi-channel photon counting",
                                 "observable": "harmonic photon statistics (cross-correlations, two-mode squeezing)"},
                    label="Theidel et al. 2024: quantum-optical signatures of semiconductor HHG")


register_preset("theidel2024", _theidel2024, reference="Theidel et al., PRX Quantum 5, 040319 (2024)", notes={
    "medium": "unstated: the film geometry is not in the record",
    "driver.kind": "assumption: a classical (coherent) driver, the premise of the experiment; the record does not state the driver",
    "driver.mean_intensity_wcm2": "unstated: the record lists the driver intensity and focusing as missing",
    "driver.omega_au": "unstated", "driver.n_cycles": "unstated", "driver.cep": _CEP0,
    "target.kind": "stated: a semiconductor thin film (record platform)", "target.species": "stated: semiconductor thin film (the material is not in the record)",
    "target.model": "assumption: phenomenological", "target.params.thickness_um": "unstated", "target.params.band_gap_ev": "unstated",
    "detector": "unstated: multi-channel photon counting; the detection parameters are not in the record",
    "conditions.detection": "stated: record platform",
    "conditions.observable": "stated: the record's quantities (record theidel2024: cs_ratio_min, schmidt_number_max)"})


def _lemieux2025():
    return Scenario(DriverSpec("pump_plus_bsv_seed", UNSTATED, omega_au=UNSTATED, n_cycles=UNSTATED,
                               params={"seed_n_modes": UNSTATED, "seed_to_pump_ratio": UNSTATED, "seed_omega_ratio": UNSTATED}),
                    TargetSpec("material", "ZnO", "phenomenological", {"thickness_um": UNSTATED, "band_gap_ev": UNSTATED}), None, None,
                    {"observable": "g2 of the high-harmonic sidebands"},
                    label="Lemieux et al. 2025: photon bunching of ZnO harmonic sidebands with a BSV seed")


register_preset("lemieux2025", _lemieux2025, reference="Lemieux et al., Nat. Photon. 19, 767 (2025)", notes={
    "medium": "unstated: the sample geometry is not in the record",
    "driver.kind": "stated: high-harmonic sidebands perturbed by bright squeezed vacuum (record platform)",
    "driver.params.seed_n_modes": "unstated: the record lists the BSV seed mode number as missing",
    "driver.params.seed_to_pump_ratio": "unstated: the record lists the seed/pump ratio as missing", "driver.params.seed_omega_ratio": "unstated",
    "driver.mean_intensity_wcm2": "unstated", "driver.omega_au": "unstated", "driver.n_cycles": "unstated",
    "driver.cep": "assumption: 0 (the coherent pump's carrier-envelope phase is not stated)",
    "target.kind": "stated: a solid", "target.species": "stated: ZnO (record platform)", "target.model": "assumption: phenomenological",
    "target.params.thickness_um": "unstated", "target.params.band_gap_ev": "unstated",
    "detector": "unstated: sideband photon correlations; the detection parameters are not in the record",
    "conditions.observable": "stated: record platform"})


def _kern2026():
    return Scenario(DriverSpec("bsv_schmidt", UNSTATED, omega_au=UNSTATED, n_cycles=UNSTATED, params={"weights_preset": "kern2026"}),
                    TargetSpec("free_field", "vacuum", "none"), None, None,
                    {"mean_duration_fs": 27.2, "duration_std_fs": 5.5, "measurement": "single-shot spectral interferometry"},
                    label="Kern et al. 2026: femtosecond BSV from high-gain PDC")


register_preset("kern2026", _kern2026, reference="Kern et al., Optica 13, 395 (2026)", notes={
    "medium": "stated: none (the source itself is characterized)",
    "driver.kind": "stated: BSV from high-gain PDC (record platform)",
    "driver.params.weights_preset": "derived: the Schmidt weights of the library's preset (bsv_source.kern2026_preset), fitted to the "
                                    "paper's mean and spread of the durations; their participation number is 1.08 for degenerate "
                                    "and 1.52 for twin-beam amplitudes (the paper infers 1.62 modes)",
    "driver.params.statistics": "assumption: degenerate BSV", "driver.mean_intensity_wcm2": "unstated",
    "driver.omega_au": "unstated: not in the record (the library's experiment-facing analyses use 1600 nm)",
    "driver.n_cycles": "unstated: the durations are kept as measured, in conditions", "driver.cep": _CEP0_BSV,
    "target.kind": "stated: no emitter (the experiment characterizes the source)", "target.species": "stated: none",
    "target.model": "stated: none",
    "detector": "stated: single-shot spectral interferometry (record platform); not a library detector",
    "conditions.mean_duration_fs": "stated: 27.2 fs (record kern2026: mean_duration_fs; the single-peak shots, 6 % of all, that the "
                                   "paper's statistics use)",
    "conditions.duration_std_fs": "stated: 5.5 fs (record kern2026: duration_std_fs)",
    "conditions.measurement": "stated: record platform"})


# ----- library scenarios next to those of the registered predictions (not published experiments) -----
def _argon_bsv():
    return Scenario(DriverSpec("bsv", 1.5e14, omega_au=45.5634 / 800.0, n_cycles=8.0, params={"n_modes": 1, "statistics": "degenerate"}),
                    TargetSpec("atom", "Ar", "sfa", {"rate_model": "adk"}), conditions={"photons_per_pulse": 2e12}, label="argon-bsv")


register_preset("argon-bsv", _argon_bsv,
                reference="ultrafastq: the gas-phase scenario of the registered predictions on the quantum state of the harmonics, the "
                          "back-action on the driver, collective effects and attosecond metrology",
                notes={"driver.kind": "assumption: chosen, single-mode bright squeezed vacuum (the quantum driver of the predictions)",
                       "driver.params.n_modes": "assumption: chosen, 1", "driver.params.statistics": "assumption: degenerate BSV",
                       "driver.mean_intensity_wcm2": "assumption: chosen, 1.5e14 W/cm^2 (below argon's saturation for the mean shot)",
                       "driver.omega_au": "assumption: chosen, 800 nm", "driver.n_cycles": "assumption: chosen, 8 cycles (sin^2)",
                       "driver.cep": "assumption: 0 (BSV has no defined phase)", "target.kind": "assumption: chosen, an atom",
                       "target.species": "assumption: chosen, argon", "target.model": "assumption: the strong-field approximation",
                       "target.params.rate_model": "assumption: ADK rates (PPT is not budgeted in the predictions)",
                       "target.params.depletion": "assumption: the kind's default, True (ground-state depletion over the pulse)",
                       "medium": "unstated: a single atom; the collective questions state the jet in their inputs",
                       "detector": "unstated: each question states its detection",
                       "conditions.photons_per_pulse": "assumption: chosen, 2e12 driver photons per pulse"})


def _h2plus_bsv():
    return Scenario(DriverSpec("bsv", 2e14, omega_au=45.5634 / 780.0, n_cycles=8.0, params={"n_modes": 1, "statistics": "degenerate"}),
                    TargetSpec("molecule", "H2+", "tdse3d", {"R_bohr": 2.0}), conditions={"photons_per_pulse": 1e12}, label="h2plus-bsv")


register_preset("h2plus-bsv", _h2plus_bsv,
                reference="ultrafastq: the molecular scenario of the registered prediction on molecules (aligned H2+ at R = 2 bohr)",
                notes={"driver.kind": "assumption: chosen, single-mode BSV (the even-harmonic question adds a weak quantum 2 omega mode)",
                       "driver.params.n_modes": "assumption: chosen, 1", "driver.params.statistics": "assumption: degenerate BSV",
                       "target.params.alignment": "assumption: the kind's default, parallel (the molecular axis along the field)",
                       "target.params.l_max": "assumption: the kind's default, 50 (the questions state their own partial-wave cutoff)",
                       "driver.mean_intensity_wcm2": "assumption: chosen, 2e14 W/cm^2", "driver.omega_au": "assumption: chosen, 780 nm",
                       "driver.n_cycles": "assumption: chosen, 8 cycles (sin^2)", "driver.cep": _CEP0_BSV,
                       "target.kind": "assumption: chosen, a linear molecule aligned with the field",
                       "target.species": "assumption: chosen, H2+ (one electron: no single-active-electron model needed)",
                       "target.model": "assumption: the 3D partial-wave TDSE (tdse3d.molecular)",
                       "target.params.R_bohr": "assumption: chosen, R = 2 bohr (equilibrium)", "medium": "unstated: a single molecule",
                       "detector": "unstated: each question states its detection",
                       "conditions.photons_per_pulse": "assumption: chosen, 1e12 driver photons per pulse"})
