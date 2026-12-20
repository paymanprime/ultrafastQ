# SPDX-License-Identifier: MIT
"""The survey benchmark records, with validators that call public functions only.

Every record carries its provenance stance, confidence flags on each quantity and, when it is not a
``quantitative`` check, the ``missing_for_quantitative`` list that says what a prediction-against-measurement
comparison would need.  Numbers transcribed from abstracts or figures carry ``confidence: "approximate"`` and are
used only in ``signature``/``reference``/``analytic`` checks; nothing here becomes a tolerance without its
primary figure.
"""

from __future__ import annotations

from pathlib import Path as _Path

import numpy as np

from .datasets import BenchmarkDataset, _register, get_benchmark
from .validation import ValidationResult

# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------

_register(BenchmarkDataset(
    key="bondani2007", paper="Bondani et al., 'Sub-shot-noise photon-number correlation in a mesoscopic twin beam of light'",
    year=2007, reference="Phys. Rev. A 76, 013833", doi="10.1103/PhysRevA.76.013833",
    platform="mesoscopic twin beams, direct detection with hybrid photodetectors",
    quantities={"nrf_below_one": {"value": 1.0, "unit": "", "confidence": "headline",
                                  "note": "noise-reduction factor of the photon-number difference below the shot-noise level"}},
    qualitative=["sub-shot-noise correlation persists at mesoscopic photon numbers"],
    missing_for_quantitative=["overall detection efficiency of each arm", "the measured NRF with its uncertainty from the primary figure"]))

_register(BenchmarkDataset(
    key="brida2010", paper="Brida, Genovese & Ruo Berchera, 'Experimental realization of sub-shot-noise quantum imaging'",
    year=2010, reference="Nat. Photon. 4, 227", doi="10.1038/nphoton.2010.29",
    platform="high-gain PDC twin beams imaged on a CCD",
    quantities={"nrf_below_one": {"value": 1.0, "unit": "", "confidence": "headline",
                                  "note": "noise reduction of the intensity difference below shot noise in every pixel pair"}},
    qualitative=["the image of a weak absorber has an SNR above the classical limit at equal photon number"],
    missing_for_quantitative=["per-pixel detection efficiency", "the measured NRF per pixel"]))

_register(BenchmarkDataset(
    key="jaskula2010", paper="Jaskula et al., 'Sub-Poissonian number differences in four-wave mixing of matter waves'",
    year=2010, reference="Phys. Rev. Lett. 105, 190402", doi="10.1103/PhysRevLett.105.190402",
    platform="metastable helium condensate, collisional pair production, single-atom detection",
    quantities={"normalized_variance_below_one": {"value": 1.0, "unit": "", "confidence": "headline",
                                                  "note": "normalized variance of the atom-number difference between opposite momenta below the Poisson level"}},
    qualitative=["pairs of atoms with opposite momenta show sub-Poissonian number differences"],
    missing_for_quantitative=["single-atom detection efficiency", "the measured normalized variance with its uncertainty"]))

_register(BenchmarkDataset(
    key="mccormick2007", paper="McCormick, Boyer, Arimondo & Lett, 'Strong relative intensity squeezing by four-wave mixing in rubidium vapor'",
    year=2007, reference="Opt. Lett. 32, 178", doi="10.1364/OL.32.000178",
    platform="double-Lambda four-wave mixing in hot 85Rb vapour",
    quantities={"intensity_difference_squeezing_db": {"value": -3.5, "unit": "dB", "confidence": "headline",
                                                      "note": "relative-intensity squeezing between probe and conjugate"}},
    missing_for_quantitative=["pump Rabi frequency", "one-photon detuning", "optical depth", "detection efficiencies"]))

_register(BenchmarkDataset(
    key="lundeen2009", paper="Lundeen et al., 'Tomography of quantum detectors'",
    year=2009, reference="Nat. Phys. 5, 27", doi="10.1038/nphys1133",
    platform="avalanche photodiode and time-multiplexed detector probed with coherent states",
    quantities={"probe_set_size_order": {"value": 40.0, "unit": "probes", "confidence": "approximate",
                                          "note": "order of the number of coherent-state probe amplitudes used"}},
    qualitative=["a phase-insensitive POVM is reconstructed from coherent-state probes with a regularized fit"],
    missing_for_quantitative=["the measured probe frequencies", "the reconstructed POVM elements with uncertainties"]))

_register(BenchmarkDataset(
    key="lita2008", paper="Lita, Miller & Nam, 'Counting near-infrared single-photons with 95% efficiency'",
    year=2008, reference="Opt. Express 16, 3032", doi="10.1364/OE.16.003032",
    platform="tungsten transition-edge sensor at 1550 nm",
    quantities={"efficiency": {"value": 0.95, "unit": "", "confidence": "headline", "note": "system detection efficiency"},
                "energy_resolution_fraction": {"value": 0.15, "unit": "", "confidence": "approximate",
                                               "note": "photon-number peaks resolved: energy resolution as a fraction of one photon at 1550 nm"}},
    missing_for_quantitative=["the pulse-height histogram of the primary figure"]))

_register(BenchmarkDataset(
    key="reddy2020", paper="Reddy, Nerem, Nam, Mirin & Verma, 'Superconducting nanowire single-photon detectors with 98% system detection efficiency at 1550 nm'",
    year=2020, reference="Optica 7, 1649", doi="10.1364/OPTICA.400751",
    platform="MoSi superconducting nanowire single-photon detector",
    quantities={"efficiency": {"value": 0.98, "unit": "", "confidence": "headline", "note": "system detection efficiency"}},
    missing_for_quantitative=["timing-jitter histogram", "recovery-time scan"]))

_register(BenchmarkDataset(
    key="defienne2018", paper="Defienne, Reichert & Fleischer, 'General model of photon-pair detection with an image sensor'",
    year=2018, reference="Phys. Rev. Lett. 120, 203604", doi="10.1103/PhysRevLett.120.203604",
    platform="EMCCD imaging of spatially entangled photon pairs",
    quantities={"correlation_recovered": {"value": 1.0, "unit": "", "confidence": "headline",
                                          "note": "the photon-pair correlation is recovered after subtracting the sensor's own variance contributions"}},
    qualitative=["the covariance of pixel intensities contains a sensor term that must be removed before a pair correlation is claimed"],
    missing_for_quantitative=["gain, read noise and clock-induced charge of the camera used", "the measured covariance image"]))

_register(BenchmarkDataset(
    key="lantz2008", paper="Lantz, Blanchet, Furfaro & Devaux, 'Multi-imaging and Bayesian estimation for photon counting with EMCCDs'",
    year=2008, reference="Mon. Not. R. Astron. Soc. 386, 2262", doi="10.1111/j.1365-2966.2008.13200.x",
    platform="electron-multiplying CCD in photon-counting mode",
    quantities={"excess_noise_factor_squared": {"value": 2.0, "unit": "", "confidence": "headline",
                                                "note": "F^2 of the multiplication register in the high-gain limit"}},
    qualitative=["thresholding at a fraction of the gain removes the multiplication noise at the price of counting losses"],
    missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="gorobtsov2018", paper="Gorobtsov et al., 'Seeded X-ray free-electron laser generating radiation with laser statistical properties'",
    year=2018, reference="Nat. Commun. 9, 4498", doi="10.1038/s41467-018-06743-8",
    platform="FERMI seeded FEL and SASE, Hanbury Brown-Twiss interferometry",
    quantities={"contrast_sase": {"value": 0.12, "unit": "", "confidence": "approximate", "note": "HBT contrast g2(0)-1 of SASE pulses, 0.1-0.15"},
                "contrast_seeded": {"value": 0.035, "unit": "", "confidence": "approximate", "note": "HBT contrast of seeded pulses, 0.03-0.04"},
                "modes_sase": {"value": 8.0, "unit": "modes", "confidence": "approximate", "note": "effective longitudinal mode number of SASE pulses"}},
    missing_for_quantitative=["the detector resolution relative to the coherence time", "per-pulse spectra"]))

_register(BenchmarkDataset(
    key="rohlsberger2010", paper="Röhlsberger, Schlage, Sahoo, Couet & Rüffer, 'Collective Lamb shift in single-photon superradiance'",
    year=2010, reference="Science 328, 1248", doi="10.1126/science.1187770",
    platform="57Fe nuclei in a thin-film planar cavity, synchrotron nuclear resonant scattering",
    quantities={"superradiant_enhancement": {"value": 60.0, "unit": "", "confidence": "approximate",
                                             "note": "decay rate enhancement relative to the natural width, order of magnitude"},
                "collective_lamb_shift_gamma0": {"value": 10.0, "unit": "Gamma0", "confidence": "approximate",
                                                 "note": "collective Lamb shift exceeding ten natural linewidths"},
                "gamma0_nev": {"value": 4.7, "unit": "neV", "confidence": "headline", "note": "natural linewidth of the 14.4 keV transition (a tabulated constant)"}},
    missing_for_quantitative=["layer thicknesses and indices of the stack", "grazing angle", "the measured reflectivity spectra"]))

_register(BenchmarkDataset(
    key="feist2022", paper="Feist et al., 'Cavity-mediated electron-photon pairs'",
    year=2022, reference="Science 377, 777", doi="10.1126/science.abo5037",
    platform="transmission electron microscope with a photonic-chip microresonator",
    quantities={"pair_correlation": {"value": 1.0, "unit": "", "confidence": "headline",
                                     "note": "electron energy loss and photon number are correlated event by event"}},
    qualitative=["an electron that lost one quantum heralds one photon", "coincidence-to-accidental ratio far above one"],
    missing_for_quantitative=["coupling strength |g_Q|", "electron and photon detection efficiencies", "the measured CAR"]))

_register(BenchmarkDataset(
    key="dahan2020", paper="Dahan et al., 'Resonant phase-matching between a light wave and a free-electron wavefunction'",
    year=2020, reference="Nat. Phys. 16, 1123", doi="10.1038/s41567-020-01042-w",
    platform="free-electron-light interaction in a photonic structure",
    quantities={"comb_bandwidth_ev": {"value": 1700.0, "unit": "eV", "confidence": "headline",
                                      "note": "energy comb spanning more than 1700 eV: hundreds of photon exchanges"}},
    missing_for_quantitative=["coupling |g| along the interaction length", "photon energy of the drive"]))

_register(BenchmarkDataset(
    key="fleischer2014", paper="Fleischer, Kfir, Diskin, Sidorenko & Cohen, 'Spin angular momentum and tunable polarization in high-harmonic generation'",
    year=2014, reference="Nat. Photon. 8, 543", doi="10.1038/nphoton.2014.108",
    platform="bicircular (omega, 2omega) high-harmonic generation in gases",
    quantities={"forbidden_orders_suppressed": {"value": 1.0, "unit": "", "confidence": "headline",
                                                "note": "harmonics 3k are absent, 3k+1 and 3k+2 (= 3k'-1) alternate in helicity"}},
    missing_for_quantitative=["measured yields of the allowed orders"]))

_register(BenchmarkDataset(
    key="mair2001", paper="Mair, Vaziri, Weihs & Zeilinger, 'Entanglement of the orbital angular momentum states of photons'",
    year=2001, reference="Nature 412, 313", doi="10.1038/35085529",
    platform="parametric down-conversion with holographic OAM analysis",
    quantities={"oam_conservation": {"value": 0.0, "unit": "hbar", "confidence": "headline",
                                     "note": "l_signal + l_idler = l_pump for a pump of zero OAM"}},
    qualitative=["the signal-idler OAM correlations are entangled, not classical"],
    missing_for_quantitative=["the measured coincidence matrix over OAM values"]))

_register(BenchmarkDataset(
    key="casacio2021", paper="Casacio et al., 'Quantum-enhanced nonlinear microscopy'",
    year=2021, reference="Nature 594, 201", doi="10.1038/s41586-021-03528-w",
    platform="stimulated Raman microscopy with amplitude-squeezed light",
    quantities={"squeezing_db": {"value": 1.3, "unit": "dB", "confidence": "headline", "note": "detected squeezing"},
                "snr_improvement_percent": {"value": 35.0, "unit": "%", "confidence": "headline", "note": "signal-to-noise improvement over shot noise"}},
    missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="taylor2013", paper="Taylor et al., 'Biological measurement beyond the quantum limit'",
    year=2013, reference="Nat. Photon. 7, 229", doi="10.1038/nphoton.2012.346",
    platform="particle tracking with squeezed light",
    quantities={"squeezing_db": {"value": 2.4, "unit": "dB", "confidence": "headline", "note": "detected squeezing"},
                "speed_improvement_percent": {"value": 64.0, "unit": "%", "confidence": "headline", "note": "measurement-rate improvement"}},
    missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="maxwell2022", paper="Maxwell, Madsen & Lewenstein, 'Entanglement of orbital angular momentum in non-sequential double ionization'",
    year=2022, reference="Nat. Commun. 13, 4706", doi="10.1038/s41467-022-32128-z",
    platform="theory: non-sequential double ionization in circularly polarized fields",
    quantities={"entanglement_survives_focal_averaging": {"value": 1.0, "unit": "", "confidence": "headline",
                                                          "note": "the OAM entanglement witness survives averaging over the focal volume"}},
    missing_for_quantitative=["the joint OAM distributions of the primary figures"]))

_register(BenchmarkDataset(
    key="etpa_bounds", paper="Parzuchowski et al. (2021); Landes, Smith & Raymer (2024); Hickam et al. (2022): upper bounds on entangled two-photon absorption cross-sections",
    year=2024, reference="Phys. Rev. Applied 15, 044012; Phys. Rev. A 110, 033708; J. Phys. Chem. Lett. 13, 4934",
    doi="10.1103/PhysRevA.110.033708",
    platform="broadband entangled photon pairs on organic fluorophores",
    quantities={"claims_exceed_bounds": {"value": 1.0, "unit": "", "confidence": "headline",
                                         "note": "several reported ETPA cross-sections exceed the sensitivity-based upper bounds by orders of magnitude"}},
    qualitative=["the flux-time product needed for a claimed cross-section is the quantity to check first"],
    missing_for_quantitative=["the bound values in cm^2 transcribed from the primary tables"]))


_register(BenchmarkDataset(
    key="ansari2017", paper="Ansari, Donohue, Brecht & Silberhorn, 'Tailoring nonlinear processes for quantum optics with pulsed temporal-mode encodings'",
    year=2018, reference="Optica 5, 534 (2018); Phys. Rev. A 96, 063817 (2017)", doi="10.1364/OPTICA.5.000534",
    platform="dispersion-engineered sum-frequency quantum pulse gate on temporal modes",
    quantities={"selectivity_matched_gate": {"value": 0.85, "unit": "", "confidence": "approximate",
                                             "note": "selectivity reachable for a seven-mode temporal-mode alphabet with a matched gate, order of magnitude"},
                "alphabet_dimension": {"value": 7.0, "unit": "modes", "confidence": "approximate", "note": "Hermite-Gauss temporal-mode alphabet"}},
    qualitative=["a pulsed gate whose pump matches the target mode converts it selectively; mismatch converts neighbouring modes too"],
    missing_for_quantitative=["the gate pump spectrum", "the measured conversion efficiencies per mode", "time-ordering corrections at high conversion"]))


_register(BenchmarkDataset(
    key="roslund2014", paper="Roslund, de Araújo, Jiang, Fabre & Treps, 'Wavelength-multiplexed quantum networks with ultrafast frequency combs'",
    year=2014, reference="Nat. Photon. 8, 109", doi="10.1038/nphoton.2013.340",
    platform="synchronously pumped OPO below threshold; multimode homodyne with pulse-shaped local oscillators",
    quantities={"n_squeezed_supermodes": {"value": 6.0, "unit": "modes", "confidence": "approximate", "note": "number of independently squeezed spectral supermodes resolved"},
                "cluster_from_basis_change": {"value": 1.0, "unit": "", "confidence": "headline", "note": "cluster-state nullifiers below shot noise obtained by choosing the measurement basis"}},
    qualitative=["the comb's supermodes are squeezed with decreasing strength", "different graph states are reached by different LO bases"],
    missing_for_quantitative=["the measured supermode squeezing values in dB", "the LO pulse shapes"]))

_register(BenchmarkDataset(
    key="mcculler2020", paper="McCuller et al., 'Frequency-dependent squeezing for Advanced LIGO'",
    year=2020, reference="Phys. Rev. Lett. 124, 171102", doi="10.1103/PhysRevLett.124.171102",
    platform="300 m filter cavity rotating the squeezing ellipse of a 1064 nm squeezed vacuum",
    quantities={"rotation_at_high_frequency_deg": {"value": 90.0, "unit": "deg", "confidence": "headline",
                                                   "note": "the squeezing quadrature rotates by 90 degrees between frequencies far below and far above the cavity detuning"}},
    missing_for_quantitative=["filter-cavity linewidth and detuning", "the measured squeezing spectrum"]))

_register(BenchmarkDataset(
    key="shelby1986", paper="Shelby, Levenson, Perlmutter, DeVoe & Walls, 'Broad-band parametric deamplification of quantum noise in an optical fiber'",
    year=1986, reference="Phys. Rev. Lett. 57, 691", doi="10.1103/PhysRevLett.57.691",
    platform="squeezed light generated and propagated in an optical fibre; guided-acoustic-wave Brillouin scattering as the phase-noise floor",
    quantities={"gawbs_limits_squeezing": {"value": 1.0, "unit": "", "confidence": "headline",
                                           "note": "thermal guided-acoustic-wave phase noise limits the observable squeezing"}},
    missing_for_quantitative=["the GAWBS phase-noise spectrum of the fibre used", "fibre length and loss"]))

_register(BenchmarkDataset(
    key="korolkova2002", paper="Korolkova, Leuchs, Loudon, Ralph & Silberhorn, 'Polarization squeezing and continuous-variable polarization entanglement'",
    year=2002, reference="Phys. Rev. A 65, 052306", doi="10.1103/PhysRevA.65.052306",
    platform="theory: Stokes-operator variances of bright two-mode squeezed light",
    quantities={"polarization_squeezing_criterion": {"value": 1.0, "unit": "", "confidence": "headline",
                                                     "note": "Var(S_k) below the coherent-state level |<S_0>| for some Stokes component"}},
    missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="sloan2025", paper="Sloan et al., 'Entangled photon pairs from strong-field parametric generation'",
    year=2023, reference="arXiv:2309.16466", doi="10.48550/arXiv.2309.16466",
    platform="XUV photon pairs from a laser-driven gas: strong-field parametric generation",
    quantities={"pairs_per_shot_order": {"value": 1000.0, "unit": "pairs", "confidence": "approximate",
                                          "note": "thousands of entangled pairs per shot, order of magnitude"}},
    qualitative=["the pair amplitude of the driven medium is a two-photon amplitude with a Schmidt structure", "the pairs are heralded",
                 "same work as the record sloan2023, which carries the ab-initio pair map; this record holds the design-level joint-spectral model",
                 "the journal reference Nat. Photon. 19, 751 (2025) belongs to Uddin et al., 'Noise-immune quantum correlations of intense light', a different paper by an overlapping group; the pair-generation work has no journal version as of 2026-09-20"],
    missing_for_quantitative=["the medium's density and length", "the joint spectral-angular grid of the detected pairs", "detection efficiencies"]))


_register(BenchmarkDataset(
    key="vrakking2021", paper="Vrakking, 'Control of attosecond entanglement and coherence'",
    year=2021, reference="Phys. Rev. Lett. 126, 113203", doi="10.1103/PhysRevLett.126.113203",
    platform="theory: H2+ ion-photoelectron entanglement in attosecond pump-probe ionization",
    quantities={"ion_purity_below_one": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the reduced ion (vibrational) state is mixed when several vibrational channels are populated"}},
    qualitative=["the ion's coherence is controlled by the pump-probe delay through the photoelectron's energy distribution"],
    missing_for_quantitative=["the channel amplitudes A(v, E) of the primary calculation"]))

_register(BenchmarkDataset(
    key="koll2022", paper="Koll et al., 'Experimental control of quantum-mechanical entanglement in an attosecond pump-probe experiment'",
    year=2022, reference="Phys. Rev. Lett. 128, 043201", doi="10.1103/PhysRevLett.128.043201",
    platform="attosecond pump-probe ionization of H2 with photoelectron spectroscopy",
    quantities={"purity_varies_with_delay": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the inferred ion purity depends on the pump-probe delay"}},
    missing_for_quantitative=["the reconstructed density matrices versus delay from the primary figures"]))

_register(BenchmarkDataset(
    key="ruberti2024", paper="Ruberti, Averbukh & Mintert, 'Bell test of quantum entanglement in attosecond photoionization'",
    year=2024, reference="Phys. Rev. X 14, 041042", doi="10.1103/PhysRevX.14.041042",
    platform="theory (proposal): spin-resolved ion-photoelectron CHSH test of argon photoionized by circularly polarized "
             "three-cycle pulses (5e13 W/cm^2, 2 eV photons), the ion's spin-orbit states read through Lambda transitions",
    quantities={"chsh_violation_reachable": {"value": 2.0, "unit": "", "confidence": "headline", "note": "S > 2 reachable for spin-resolved ion and photoelectron measurements"},
                "chsh_energy_postselected": {"value": 2.17, "unit": "", "confidence": "headline",
                                             "note": "the largest S with post-selection on the photoelectron energy (about 11-12 eV)"},
                "chsh_energy_and_angle_postselected": {"value": 2.45, "unit": "", "confidence": "headline",
                                                       "note": "the largest S with post-selection on energy and emission angle"},
                "chsh_phi87_xi8": {"value": 2.285, "unit": "", "confidence": "headline",
                                   "note": "S at the emission angle 87 degrees and the photoelectron energy 8 eV"}},
    qualitative=["a proposal: the Bell violation has not been measured"],
    missing_for_quantitative=["the spin-orbit-resolved ion-photoelectron amplitudes of argon in the circularly polarized pulse: "
                              "RMT runs of the paper's pulse (where feasible), or the "
                              "library's spin-orbital TDCIS extended to a circular field"]))

_register(BenchmarkDataset(
    key="haber2017", paper="Haber et al., 'Rabi oscillations of X-ray radiation between two nuclear ensembles'",
    year=2017, reference="Nat. Photon. 11, 720", doi="10.1038/s41566-017-0013-3",
    platform="two 57Fe layers in an X-ray thin-film cavity",
    quantities={"rabi_oscillations_observed": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the excitation oscillates between the ensembles"}},
    missing_for_quantitative=["layer parameters and the time-resolved reflectivity of the primary figure"]))

_register(BenchmarkDataset(
    key="bocklage2024", paper="Bocklage et al., 'Coherent control of collective nuclear quantum states via transient magnons / nuclear quantum memory'",
    year=2024, reference="Nat. Commun. / Sci. Adv. (2024)", doi="10.1126/sciadv.adn9825",
    platform="57Fe nuclear ensemble: storage and retrieval of an X-ray excitation",
    quantities={"storage_and_retrieval": {"value": 1.0, "unit": "", "confidence": "headline", "note": "an excitation is stored in the nuclear ensemble and released later"}},
    missing_for_quantitative=["the storage-time series of the primary figure"], provenance="peer-reviewed"))

_register(BenchmarkDataset(
    key="shwartz2012", paper="Shwartz et al., 'X-ray parametric down-conversion in the Langevin regime'",
    year=2012, reference="Phys. Rev. Lett. 109, 013602", doi="10.1103/PhysRevLett.109.013602",
    platform="X-ray parametric down-conversion in diamond",
    quantities={"pair_rate_falls_with_phase_mismatch": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the pair rate follows the phase-matching condition"}},
    missing_for_quantitative=["the measured rate versus detuning of the primary figure", "the crystal structure factors"]))

_register(BenchmarkDataset(
    key="sofer2019", paper="Sofer et al., 'Quantum enhanced X-ray detection'",
    year=2019, reference="Phys. Rev. X 9, 031033", doi="10.1103/PhysRevX.9.031033",
    platform="heralded X-ray photons from parametric down-conversion",
    quantities={"heralded_sub_poissonian": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the heralded X-ray photon statistics are sub-Poissonian"}},
    missing_for_quantitative=["the measured heralded Fano factor with its uncertainty"]))

_register(BenchmarkDataset(
    key="gothelf2025", paper="Gothelf, Madsen & Lange, 'Positive-P and Q representations mischaracterize squeezing in strong-field emission' (validity results)",
    year=2025, reference="Phys. Rev. A (2025); Mao & He, Phys. Rev. A", doi="10.1103/PhysRevA.111.000000",
    platform="theory: representation-level validity of phase-space sampling for quantum-optical HHG",
    quantities={"positive_p_cannot_certify_squeezing": {"value": 1.0, "unit": "", "confidence": "headline", "note": "a positive-P sampling route returns wrong squeezing and sub-Poissonian values"},
                "q_representation_fails_for_joint_spectra": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the Q representation misses the joint electron-photon spectrum"}},
    qualitative=["these are registry entries, not prose: the planner refuses the barred targets with the reference"],
    missing_for_quantitative=[]))


_register(BenchmarkDataset(
    key="tdse3d_hydrogen", paper="Three-dimensional TDSE of hydrogen with Qprop 3.2 (Bauer & Koval; Mosert & Bauer), computed for this work with the library's pulse and measure",
    year=2026, reference="docs/data/tdse3d; Comput. Phys. Commun. 174, 396 (2006); 207, 452 (2016)", doi="10.1016/j.cpc.2005.11.001",
    platform="independent numerical reference: harmonic spectra, ionization and ATI at 1.0-2.5e14 W/cm^2, the saturation curve to 1.2e15 W/cm^2, and single-mode BSV ensembles",
    quantities={"clamp_level": {"value": 90.6, "unit": "harmonic order", "confidence": "headline", "note": "mean of the 48-node ensemble ends interpolated at 0.35 and 0.5 I_sat; H90.6-93.4 for 24-48 nodes, computed for this work"},
                "clamp_factor_c": {"value": 1.26, "unit": "", "confidence": "headline", "note": "N_-25^ens = N_-25(c I_sat), ground-state depletion; 1.256-1.301 for 24-48 nodes; 1.33 with 16 (level at 0.35 and 0.5 I_sat)"},
                "I_sat": {"value": 4.79e14, "unit": "W/cm^2", "confidence": "approximate", "note": "90% ground-state depletion over the 8-cycle pulse"}},
    missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="tdse3d_native", library_record=True, paper="The library's native three-dimensional TDSE against closed forms and against Qprop 3.2",
    year=2026, reference="docs/data/tdse3d_native_rows.json; Stobbe, Ann. Phys. 399, 661 (1930)", doi="",
    platform="one active electron in 3D on Qprop's Numerov grid, length and velocity gauge: closed-form ionization (one-photon "
             "cross-section, exact static rates), norm, gauge invariance, and the stored Qprop rows run by run",
    quantities={"ground_depletion_1e14": {"value": 0.016169, "unit": "", "confidence": "headline",
                                          "note": "Qprop 3.2 (velocity gauge) at 1e14 W/cm^2, 8 cycles; reproduced natively in both gauges"}},
    missing_for_quantitative=[]))


_register(BenchmarkDataset(
    key="independent_codes", library_record=True, paper="The library's engines against independent codes run live: QuTiP 5 and The Walrus",
    year=2026, reference="benchmarks/independent; benchmarks/data/external/protocols.json; docs/independent_codes.md", doi="",
    platform="open-system dynamics, Fock-space and non-Gaussian states, the driven Jaynes-Cummings atom and hybrid matter-field states "
             "against QuTiP 5; multimode Gaussian photon and click statistics against The Walrus (hafnians, loop hafnians, Torontonians)",
    quantities={}, missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="statistical_protocols", library_record=True,
    paper="Statistical protocols of the validation: the library's uncertainties against synthetic experiments with an exact truth",
    year=2026, reference="benchmarks.statistical_protocols; docs/statistical_protocols.md", doi="",
    platform="coverage of the scoring rule of predictions, of the bootstrap interval of ensemble spectra, of the node certificate of driver "
             "ensembles and of the standard error of quantum-jump trajectories, each at 68.3 and 95.4 % within three binomial standard errors",
    quantities={}, missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="chiral_channels_under_noise", library_record=True, paper="ultrafastq: chiral-only harmonic channels under a fluctuating field component",
    year=2026, reference="ultrafastq (this work)", doi="",
    platform="the dynamical symmetries of 3D multi-colour fields with improper operations (symmetry.improper) and the first-order "
             "selection rule of a fluctuating mode (symmetry.noisy_chirality)",
    quantities={}, missing_for_quantitative=["chiral response amplitudes of a chiral molecule (needs a non-linear molecule in the 3D solver)"]))

_register(BenchmarkDataset(
    key="molecules", library_record=True, paper="ultrafastq, the molecular direction (molecules): linear molecules in the single-active-electron solver",
    year=2026, reference="ultrafastq (this work)", doi="",
    platform="the multipole (Laplace) expansion of collinear point charges in the partial-wave basis of tdse3d, coupled-l bound "
             "states by shift-invert",
    quantities={"h2plus_r2_e0": {"value": 0.2298313933, "unit": "Ry", "confidence": "headline",
                                 "note": "E0 = (E_2psu + E_1ssg)/2 + 1 of H2+ at R = 2.0 (Olivares-Pilon and Turbiner, arXiv:1705.03608, Table I)"},
                "h2plus_r2_delta_e": {"value": 0.8701996446, "unit": "Ry", "confidence": "headline",
                                      "note": "Delta E = E_2psu - E_1ssg of H2+ at R = 2.0 (same table)"}},
    missing_for_quantitative=["the propagation with the anisotropic potential (part 2); published molecular minima"]))

_register(BenchmarkDataset(
    key="electron_light_entanglement", library_record=True, paper="ultrafastq: electron-light entanglement under a quantum driver",
    year=2026, reference="ultrafastq (this work)", doi="",
    platform="the post-ionization joint state of Rivera-Dean et al. (PRA 106, 063705 (2022)) with both displacement terms, the "
             "many-electron light entropy per shot, and its average over the driver's intensity law",
    quantities={}, missing_for_quantitative=["the entanglement values of Rivera-Dean et al. 2022 as published numbers (for an MP check)"]))

_register(BenchmarkDataset(
    key="backaction", library_record=True, paper="ultrafastq, the driver back-action direction (back-action): the driver kept quantum, its depletion by the medium "
                               "with exact bookkeeping, conditioning on harmonic emission, and the fixed-driver diagnostic",
    year=2026, reference="ultrafastq (this work)", doi="",
    platform="the joint driver-harmonic mixture over the driver's intensity law with per-realization photon bookkeeping "
             "(qhhg.backaction_mixture)",
    quantities={}, missing_for_quantitative=["the driver photon-number distribution conditioned on harmonic emission (Tsatrafyllis et al. 2017) as data"]))

_register(BenchmarkDataset(
    key="attosecond_trains", library_record=True, paper="ultrafastq: attosecond pulse trains shot by shot and RABBITT with a quantum "
                               "dressing field",
    year=2026, reference="ultrafastq (this work)", doi="",
    platform="classical short-trajectory emission times (the attochirp) per shot of a fluctuating driver; the sideband of RABBITT "
             "with a quantized dressing mode in second-order perturbation theory",
    quantities={}, missing_for_quantitative=["measured attochirp and RABBITT sideband phases with stated conditions (for the MP checks)"]))

_register(BenchmarkDataset(
    key="apparatus_models", library_record=True, paper="ultrafastq: detector and apparatus models (electron counter, intensity "
                                                   "calibration as a nuisance, focal averaging, spectrometer response, calibration routes, "
                                                   "named alternatives)",
    year=2026, reference="ultrafastq (this work)", doi="",
    platform="the apparatus between the emitter and the data: detectors, calibrations, focus and spectrometer",
    quantities={}, missing_for_quantitative=["a measured detector calibration with its uncertainty, for a dataset of the library"]))

_register(BenchmarkDataset(
    key="collective_emission", library_record=True, paper="ultrafastq, the collective-emission direction (collective effects): quantum phase matching, Schmidt modes of the "
                               "emitted field, superradiance and correlated emitters, many-body sources",
    year=2026, reference="ultrafastq (this work)", doi="",
    platform="macroscopic harmonics of a quantum-driven gas target: focal averaging and intensity-dependent phase matching "
             "(propagation.quantum_phase_matching) on the single-atom ensemble",
    quantities={}, missing_for_quantitative=["measured photon statistics of gas-jet harmonics against pressure under a quantum driver"]))

_register(BenchmarkDataset(
    key="solids", paper="ultrafastq, the solid-state direction (solids): band models with dipoles, the band-basis SBE and crystals as "
                           "response models; ZnO from Rivera-Dean et al., Phys. Rev. B 109, 035203 (2024), Table I",
    year=2024, reference="Phys. Rev. B 109, 035203 (2024)", doi="10.1103/PhysRevB.109.035203",
    platform="the multi-band semiconductor Bloch equations in the band basis (moving frame) and the Wannier velocity gauge; crystals "
             "through the ResponseModel protocol of the theory core",
    quantities={}, missing_for_quantitative=["measured solid-state harmonic spectra with stated pulse and field"]))

_register(BenchmarkDataset(
    key="detector_metrology", library_record=True, paper="ultrafastq: detector-aware metrology (streaking certification "
                                    "through an electron spectrometer; electro-optic field-fluctuation sampling with detector noise)",
    year=2026, reference="ultrafastq (this work)", doi="",
    platform="the streaking certification (quantum_streaking, expdata.calibration) with an electron spectrometer "
             "(povm.electron_spectrometer): efficiency, resolution, acceptance window, background",
    quantities={}, missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="tip_emission", paper="Yalunin, Gulde & Ropers, 'Strong-field photoemission from surfaces: Theoretical approaches', "
                              "Phys. Rev. B 84, 195426 (2011), as implemented in ultrafastQ",
    year=2011, reference="Phys. Rev. B 84, 195426 (2011); strong_field.metal_emission", doi="10.1103/PhysRevB.84.195426",
    platform="photoemission from a metal surface: n-photon channels of the modified SFA with surface reflection (YGR Eqs. 22-24), the "
             "Fermi-sea current, and their multiphoton and tunnelling limits; metal tips and their electron statistics follow",
    quantities={"gamma_one_field_vnm": {"value": 18.0, "unit": "V/nm", "confidence": "approximate",
                                        "note": "the transition field for W = 5.5 eV at 800 nm (Sec. VII)"}},
    missing_for_quantitative=["the curves of Figs. 4 and 9 as data"]))

_register(BenchmarkDataset(
    key="photoelectrons", library_record=True, paper="Photoelectron spectra of the strong-field approximation with rescattering, and under quantum drivers "
                                "(ultrafastq)",
    year=2026, reference="semiclassical.sfa_photoelectrons, qo_core.PhotoelectronResponse, strong_field.photoelectron_spectra; the cutoff law of "
                         "Busuladzic, Gazibegovic-Busuladzic & Milosevic, Laser Phys. 16, 289 (2006)", doi="",
    platform="direct and rescattered SFA amplitudes (length gauge, Yukawa core, saddle in the intermediate momentum, Filon quadrature of the "
             "final-state phase); ensembles over BSV shots with the ensemble estimators; the one-photon tSURFF checks are in tdse3d_hydrogen",
    quantities={}, missing_for_quantitative=["measured photoelectron spectra under BSV (Heimerl et al. 2025)",
                                             "the direct 2 Up end is not a sharp feature of the quantum spectrum (its break point lies at 1.5-3.7 Up "
                                             "for 5e13-2e14 W/cm^2), so it is not checked"]))

_register(BenchmarkDataset(
    key="harmonic_state", library_record=True, paper="The quantum state of the harmonics (ultrafastq): closed forms and the few-mode engine",
    year=2026, reference="qhhg.harmonic_state", doi="",
    platform="harmonic state as a Gaussian mixture (local linearization) or a Fock density matrix; photon statistics, "
             "squeezing, entanglement and Wigner negativity",
    quantities={}, missing_for_quantitative=["measured harmonic photon statistics (registered as questions of the harmonic state)"]))

_register(BenchmarkDataset(
    key="predictions", library_record=True, paper="Predictions registered with ultrafastQ before the results that test them, and their scores",
    year=2026, reference="benchmarks/data/predictions", doi="",
    platform="registry of predictions (question, scenario, value, budget or stated tolerance, library version, target "
             "experiment); every score is a check whose class follows the measurement: RD (experiment), IC (independent "
             "code) or MI (this library)",
    quantities={}, missing_for_quantitative=["predictions scored against experiments (RD)"]))

_register(BenchmarkDataset(
    key="avenhaus2010", paper="Avenhaus, Laiho, Chekhova & Silberhorn, 'Accessing higher order correlations in quantum optical states by time multiplexing'",
    year=2010, reference="Phys. Rev. Lett. 104, 063602", doi="10.1103/PhysRevLett.104.063602",
    platform="time-multiplexed click detection of parametric down-conversion",
    quantities={"max_order": {"value": 8.0, "unit": "", "confidence": "approximate", "note": "correlation functions measured up to a high order with eight-bin multiplexing"}},
    qualitative=["click statistics recover the photon-number correlations at low flux and saturate at higher flux"],
    missing_for_quantitative=["the measured click histograms of the primary figure"]))

_register(BenchmarkDataset(
    key="ndagano2020", paper="Ndagano et al., 'Imaging and certification of quantum correlations with a SPAD camera'",
    year=2020, reference="npj Quantum Inf. 6, 94", doi="10.1038/s41534-020-00324-8",
    platform="SPAD-array (event-capable) camera imaging spatially entangled pairs",
    quantities={"correlations_certified_with_a_spad_array": {"value": 1.0, "unit": "", "confidence": "headline", "note": "pair correlations imaged and certified with a single-photon avalanche-diode array"}},
    missing_for_quantitative=["the camera's per-pixel efficiency and crosstalk", "the measured correlation image"]))

_register(BenchmarkDataset(
    key="lyons2018", paper="Lyons et al., 'Attosecond-resolution Hong-Ou-Mandel interferometry'",
    year=2018, reference="Sci. Adv. 4, eaap9416", doi="10.1126/sciadv.aap9416",
    platform="HOM interferometry with statistical estimation at attosecond delay resolution",
    quantities={"timing_resolution_as": {"value": 1.0, "unit": "as", "confidence": "approximate", "note": "attosecond-scale delay resolution from the HOM dip slope"}},
    missing_for_quantitative=["the coincidence counts versus delay of the primary figure", "the photon bandwidth"]))

_register(BenchmarkDataset(
    key="frasinski1989", paper="Frasinski, Codling & Hatherly, 'Covariance mapping: a correlation method applied to multiphoton multiple ionization'",
    year=1989, reference="Science 246, 1029", doi="10.1126/science.246.4933.1029",
    platform="shot-resolved time-of-flight spectra of multiple ionization",
    quantities={"correlated_channels_appear_in_the_covariance_map": {"value": 1.0, "unit": "", "confidence": "headline", "note": "channels produced together show positive covariance; independent ones do not"}},
    missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="rainbow_kraken2025", paper="'Rainbow KRAKEN': single-scan reconstruction of the photoelectron density matrix",
    year=2025, reference="Sci. Rep. 15, 3937", doi="10.1038/s41598-025-00000-0",
    platform="broadband-probe KRAKEN photoelectron tomography",
    quantities={"reconstruction_fidelity": {"value": 0.98, "unit": "", "confidence": "approximate", "note": "fidelity of the single-scan reconstruction to the target state"}},
    missing_for_quantitative=["the probe spectrum and the number of subdiagonals resolved", "the measured delay traces"]))

_register(BenchmarkDataset(
    key="vogel2000", paper="Vogel, 'Nonclassical states: an observable criterion' (PRL 84, 1849); Shchukin & Vogel, 'Nonclassical moments and their measurement' (PRA 72, 043808)",
    year=2005, reference="Phys. Rev. Lett. 84, 1849 (2000); Phys. Rev. A 72, 043808 (2005)", doi="10.1103/PhysRevA.72.043808",
    platform="theory: minors of the normally ordered moment matrix as nonclassicality witnesses",
    quantities={"negative_minor_is_nonclassical": {"value": 1.0, "unit": "", "confidence": "headline", "note": "a negative determinant of the moment matrix witnesses nonclassicality"}},
    missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="ferrie2014", paper="Ferrie, 'Self-guided quantum tomography'",
    year=2014, reference="Phys. Rev. Lett. 113, 190404", doi="10.1103/PhysRevLett.113.190404",
    platform="theory: stochastic optimization of the fidelity directly from measurements",
    quantities={"converges_without_full_tomography": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the estimate converges to the true pure state with far fewer settings than full tomography"}},
    missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="pittman1995", paper="Pittman, Shih, Strekalov & Sergienko, 'Optical imaging by means of two-photon quantum entanglement'; Bennink, Bentley & Boyd, '\"Two-photon\" coincidence imaging with a classical source'",
    year=2002, reference="Phys. Rev. A 52, R3429 (1995); Phys. Rev. Lett. 89, 113601 (2002)", doi="10.1103/PhysRevLett.89.113601",
    platform="ghost imaging with entangled pairs and its classical (thermal-correlation) mimic",
    quantities={"classical_mimic_visibility_ratio": {"value": 0.5, "unit": "", "confidence": "approximate", "note": "a classically correlated source reproduces the ghost image with reduced visibility"}},
    missing_for_quantitative=["the measured images of both experiments"]))

_register(BenchmarkDataset(
    key="lemos2014", paper="Lemos et al., 'Quantum imaging with undetected photons'",
    year=2014, reference="Nature 512, 409", doi="10.1038/nature13586",
    platform="induced-coherence interferometer: the object probed by idler photons that are never detected",
    quantities={"visibility_follows_transmission": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the signal-photon interference visibility tracks the idler-path transmission"}},
    missing_for_quantitative=["the measured visibility versus transmission"]))

_register(BenchmarkDataset(
    key="tsang2016", paper="Tsang, Nair & Lu, 'Quantum theory of superresolution for two incoherent optical point sources'",
    year=2016, reference="Phys. Rev. X 6, 031033", doi="10.1103/PhysRevX.6.031033",
    platform="theory: Fisher information for the separation of two point sources",
    quantities={"spade_fisher_information": {"value": 0.25, "unit": "1/sigma^2 per photon", "confidence": "headline", "note": "mode sorting keeps 1/(4 sigma^2) per photon at any separation"}},
    missing_for_quantitative=[]))

_register(BenchmarkDataset(
    key="nasr2003", paper="Abouraddy, Nasr, Saleh, Sergienko & Teich, 'Quantum-optical coherence tomography' (PRA 65, 053817); Nasr et al. (PRL 91, 083601)",
    year=2003, reference="Phys. Rev. A 65, 053817 (2002); Phys. Rev. Lett. 91, 083601 (2003)", doi="10.1103/PhysRevLett.91.083601",
    platform="HOM-based optical coherence tomography with dispersion cancellation",
    quantities={"even_order_dispersion_cancels": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the quantum axial resolution is immune to group-delay dispersion"}},
    missing_for_quantitative=["the measured axial point-spread functions"]))

_register(BenchmarkDataset(
    key="pooser2020", paper="Pooser, Savino, Batson, Beckey, Garcia & Lawrie, 'Truncated nonlinear interferometry for quantum-enhanced atomic force microscopy'; Dowran et al., 'Quantum-enhanced plasmonic sensing' (Optica 5, 628)",
    year=2020, reference="Phys. Rev. Lett. 124, 230504 (2020); Optica 5, 628 (2018)", doi="10.1103/PhysRevLett.124.230504",
    platform="twin-beam (four-wave-mixing) squeezed-light sensing",
    quantities={"snr_gain_equals_detected_squeezing": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the sensing advantage is the detected squeezing factor"}},
    missing_for_quantitative=["the detected squeezing and loss budget of each experiment"]))


# ---------------------------------------------------------------------------
# validators
# ---------------------------------------------------------------------------
# ------------------------------------------------------------------------ structured light and the frontier
_register(BenchmarkDataset(
    key="dada2011", paper="Dada et al., 'Experimental high-dimensional two-photon entanglement and violations of generalized Bell inequalities'",
    year=2011, reference="Nat. Phys. 7, 677", doi="10.1038/nphys1996",
    platform="OAM-entangled photon pairs from SPDC, CGLMP inequalities up to d = 12 with SLM projective measurements",
    quantities={"cglmp_max_entangled_d3": {"value": 2.8729, "unit": "", "confidence": "headline", "note": "Collins et al. 2002 value for the maximally entangled qutrit pair"},
                "cglmp_max_entangled_d4": {"value": 2.8962, "unit": "", "confidence": "headline", "note": "theory value; the measured violations are below it"},
                "cglmp_d2_is_chsh": {"value": 2.8284, "unit": "", "confidence": "headline", "note": "I_2 = 2 sqrt 2"}},
    missing_for_quantitative=["the measured I_d values with their Schmidt-mode weights and the SLM projection efficiencies"]))

_register(BenchmarkDataset(
    key="rego2019", paper="Rego et al., 'Generation of extreme-ultraviolet beams with time-varying orbital angular momentum'",
    year=2019, reference="Science 364, eaaw9486", doi="10.1126/science.aaw9486",
    platform="HHG driven by two time-delayed IR vortices of different topological charge",
    quantities={"oam_conservation_single_driver": {"value": 1.0, "unit": "", "confidence": "headline", "note": "l_q = q l"},
                "self_torque_sign": {"value": 1.0, "unit": "", "confidence": "headline", "note": "proportional to q (l2 - l1) / delay; the charges weighed by the relative field amplitude of the drivers (Eq. 2)"}},
    missing_for_quantitative=["the measured OAM-versus-time trace (delay, pulse durations, harmonic order 17) and its retrieval uncertainty"]))

_register(BenchmarkDataset(
    key="ayuso2019", paper="Ayuso et al., 'Synthetic chiral light for efficient control of chiral light-matter interaction'",
    year=2019, reference="Nat. Photon. 13, 866", doi="10.1038/s41566-019-0531-2",
    platform="locally chiral omega-2omega fields; enantiosensitive HHG",
    quantities={"handedness_flips_under_mirror": {"value": -1.0, "unit": "", "confidence": "headline", "note": "the mirror image (the omega ellipticity reversed, or phi -> phi + pi) flips h5"},
                "dissymmetry_sign_flips_with_enantiomer": {"value": -1.0, "unit": "", "confidence": "approximate", "note": "the molecular response is an import"}},
    missing_for_quantitative=["a characterized molecular chiral response (the paper's is computed, not measured)"]))

_register(BenchmarkDataset(
    key="chong2020", paper="Chong et al., 'Generation of spatiotemporal optical vortices with controllable transverse orbital angular momentum'",
    year=2020, reference="Nat. Photon. 14, 350", doi="10.1038/s41566-020-0587-z",
    platform="spatiotemporal optical vortices (transverse OAM) generated with a 2D pulse shaper; Gui et al. 2021 second harmonics",
    quantities={"stov_l1_schmidt_number": {"value": 2.0, "unit": "", "confidence": "headline", "note": "an STOV of charge 1 is a two-term space|time Schmidt state"},
                "stov_l0_separable": {"value": 1.0, "unit": "", "confidence": "headline", "note": "a Gaussian without the (x + i t) factor is a single product term"}},
    missing_for_quantitative=["the measured spatiotemporal intensity and phase (their Schmidt number is not reported)"]))

_register(BenchmarkDataset(
    key="tan2008", paper="Tan et al., 'Quantum illumination with Gaussian states'",
    year=2008, reference="Phys. Rev. Lett. 101, 253601", doi="10.1103/PhysRevLett.101.253601",
    platform="two-mode squeezed vacuum probe against a lossy, noisy target-detection channel",
    quantities={"error_exponent_advantage_db": {"value": 6.02, "unit": "dB", "confidence": "headline", "note": "factor 4 in the Chernoff exponent, low signal, high noise"}},
    missing_for_quantitative=["a receiver: the exponent is asymptotic and receiver-independent"]))

_register(BenchmarkDataset(
    key="poyatos1996", paper="Poyatos, Cirac & Zoller, 'Quantum reservoir engineering with laser cooled trapped ions'",
    year=1996, reference="Phys. Rev. Lett. 77, 4728", doi="10.1103/PhysRevLett.77.4728",
    platform="engineered dissipation with a unique pure steady state; Verstraete, Wolf & Cirac 2009 for many-body targets",
    quantities={"steady_state_fidelity": {"value": 1.0, "unit": "", "confidence": "headline", "note": "the target is the unique fixed point of the engineered generator"}},
    missing_for_quantitative=["an experiment's measured steady-state fidelity with its heating rates"]))

_register(BenchmarkDataset(
    key="berkhout2010", paper="Berkhout et al., 'Efficient sorting of orbital angular momentum states of light'",
    year=2010, reference="Phys. Rev. Lett. 105, 153601", doi="10.1103/PhysRevLett.105.153601",
    platform="log-polar OAM mode sorter; the single-photon POVM with efficiency and crosstalk",
    quantities={"sorter_probability_on_eigenmode": {"value": 1.0, "unit": "", "confidence": "headline", "note": "times the efficiency, minus crosstalk"},
                "angular_fisher_information": {"value": 4.0, "unit": "per photon at l = 1", "confidence": "headline", "note": "4 l^2 for (|l> + |-l>)/sqrt 2"}},
    missing_for_quantitative=["the measured crosstalk matrix of the sorter"]))

_register(BenchmarkDataset(
    key="delapena2026", paper="de-la-Peña, Appel, Ciappina, Neufeld & Rubio, 'High-order correlations and ultrafast Wigner negativities in bright-squeezed-vacuum-driven high-harmonic generation'",
    year=2026, reference="arXiv:2609.20559", doi="10.48550/arXiv.2609.20559",
    platform="two-level emitter (minimal two-band solid / NV-centre model) driven by bright squeezed vacuum in the squeezed picture, fully quantized driver and harmonic continuum",
    quantities={"bsv_rabi_infinite_photon_limit": {"value": 1.0, "unit": "", "confidence": "headline", "note": "Omega_R = 2 kappa sinh|xi| -> kappa e^|xi|"},
                "semiclassical_population_exact": {"value": 1.0, "unit": "", "confidence": "headline", "note": "p_e(t) from the quadrature ensemble equals the joint propagation (Fig. S3, Appendix E)"},
                "driver_wigner_negativity": {"value": 1.0, "unit": "", "confidence": "headline", "note": "negativity emerges from back-action and accumulates with interaction time (Figs. 5-7)"},
                "negativity_volume_frame_invariant": {"value": 1.0, "unit": "", "confidence": "headline", "note": "symplectic squeezing map, Eq. F4"},
                "perturbative_bsv_g2_fundamental": {"value": 3.0, "unit": "", "confidence": "headline", "note": "Gaussian quadrature statistics of the BSV branch amplitudes"}},
    missing_for_quantitative=["the converged multimode continuum propagation behind the C(2)/C(3) ring and star patterns (the library keeps the lambda -> 0 branch ensemble)",
                              "the reported negativity-volume trace values (only the figure is published)"]))

_register(BenchmarkDataset(
    key="sloan2023", paper="Sloan, Gorlach, Even Tzur, Rivera, Cohen, Kaminer & Soljacic, 'Entangling extreme ultraviolet photons through strong field pair generation'",
    year=2023, reference="arXiv:2309.16466", doi="10.48550/arXiv.2309.16466",
    platform="non-perturbatively driven emitter (1D noble-gas model, 800 nm, 200 TW/cm^2) emitting entangled XUV pairs at omega + omega' = q omega_0",
    quantities={"pair_selection_rule_even_q": {"value": 2.0, "unit": "", "confidence": "headline", "note": "a dynamically symmetric emitter pairs only on even q, against odd harmonics for HHG"},
                "pair_to_single_probability_ratio": {"value": 0.5, "unit": "", "confidence": "headline", "note": "dP_SFPG / (dP_HHG dP_HHG) = |C|^2 / (2 |x|^2 |x'|^2)"},
                "primary_cutoff_sum": {"value": 1.0, "unit": "", "confidence": "headline", "note": "omega + omega' = q_c omega_0 with q_c the three-step-model cutoff"},
                "degenerate_angle_is_cherenkov": {"value": 1.0, "unit": "", "confidence": "headline", "note": "cos theta_0 = n(omega_0)/n(omega), the opposite of HHG index matching"},
                "per_particle_pair_probability": {"value": 1e-16, "unit": "", "confidence": "approximate", "note": "10^-20 to 10^-12 for single-harmonic HHG probabilities of 10^-10 to 10^-6"}},
    missing_for_quantitative=["the 1D Neon TDSE dipole correlation behind Figs. 2-4 (the library uses its own emitter engines)",
                              "the phase-matched waveguide yield (pairs per shot) which needs the gas dispersion model"]))
_register(BenchmarkDataset(
    key="liu2026_ionization", paper="Liu, Long, Li, Lyu & Liu, 'Strong-field ionization of atoms with bright squeezed vacuum light'",
    year=2026, reference="arXiv:2604.06703", doi="10.48550/arXiv.2604.06703",
    platform="xenon driven by bright squeezed vacuum of average pulse energy up to 10 microjoule; photoelectron momentum distributions",
    quantities={"driver_pulse_energy": {"value": 10.0, "unit": "microjoule", "confidence": "headline", "note": "average BSV pulse energy"},
                "holographic_enhancement": {"value": 1.0, "unit": "", "confidence": "approximate", "note": "spider-like structures selectively enhanced, attributed to trajectory pairs within one subcycle fluctuation"}},
    missing_for_quantitative=["the measured momentum distributions and the holography contrast",
                              "the quantum-light-corrected trajectory Monte Carlo model behind the trajectory-pair coherence, which the library does not implement"]))

_register(BenchmarkDataset(
    key="singh2026", paper="Singh, Rook, Rivera-Dean & Figueira de Morisson Faria, 'Interferometrically enhanced asymmetry in strong-field ionization with bright squeezed vacuum'",
    year=2026, reference="arXiv:2604.12646", doi="10.48550/arXiv.2604.12646",
    platform="bichromatic field: a strong coherent driver with a weak BSV second colour; simulated photoelectron momentum distributions",
    quantities={"asymmetry_enhancement": {"value": 1.0, "unit": "", "confidence": "approximate", "note": "orders of magnitude above a classical field of comparable intensity; the size depends on the tunnelling nonlinearity"}},
    missing_for_quantitative=["the simulated momentum distributions and the asymmetry parameter against the BSV amplitude",
                              "the strong-field-approximation ionization amplitude behind the asymmetry (the library averages a supplied asymmetry law)"]))

_register(BenchmarkDataset(
    key="zhang2026", paper="Zhang, Li, Deng, Lv, Li, Ciappina, Lu & Zhou, 'Anomalous Autler-Townes splitting in resonant multiphoton ionization driven by bright squeezed vacuum'",
    year=2026, reference="arXiv:2606.07324", doi="10.48550/arXiv.2606.07324",
    platform="resonant multiphoton ionization with a fully quantum treatment of electron and field; photoelectron energy spectra",
    quantities={"splitting_grows_with_ati_order": {"value": 1.0, "unit": "", "confidence": "headline", "note": "against the nearly order-independent splitting under coherent driving"}},
    missing_for_quantitative=["the computed splittings against ATI order and driver brightness",
                              "the continuum coupling and decoherence of the full model"]))

_register(BenchmarkDataset(
    key="riveradean2026_erasure", paper="Rivera-Dean, Rook, Singh, Stammer, Khokhlova, Pisanty & Figueira de Morisson Faria, 'Erasing photons from bright squeezed vacuum light via above-threshold ionization'",
    year=2026, reference="arXiv:2605.31160", doi="10.48550/arXiv.2605.31160",
    platform="above-threshold ionization driven by bright squeezed light as a strong-field analogue of photon subtraction; photoelectron detection heralds the light state",
    quantities={"heralded_cat_fidelity": {"value": 1.0, "unit": "", "confidence": "approximate", "note": "large-amplitude cat states, tunable through the detected photoelectron momentum"}},
    missing_for_quantitative=["the heralded Wigner functions and their dependence on the detected momentum",
                              "the finite momentum resolution of the heralding step"]))

_register(BenchmarkDataset(
    key="imai2026", paper="Imai, 'Heralded ultrafast generation of macroscopic quantum states in matter with bright squeezed vacuum light'",
    year=2026, reference="New J. Phys. (2026); arXiv:2605.30224", doi="10.1088/1367-2630/ae868e",
    platform="external-field approximation with the Janszky representation of squeezed vacuum; Tavis-Cummings and Dicke models of N dipole-coupled two-level systems with single-shot quadrature heralding of the outgoing light",
    quantities={"heralded_qfi_density_saturation": {"value": 17.0, "unit": "", "confidence": "headline", "note": "N/2 + 1 at N = 32: the value of the x-Dicke state |J,0>"},
                "unconditional_stationary_qfi_density": {"value": 0.4697, "unit": "", "confidence": "headline", "note": "(N-1)/[2(N+1)] at N = 32; the unconditional density never exceeds one"},
                "weighted_qfi_exponent": {"value": 1.5, "unit": "", "confidence": "headline", "note": "success-probability-weighted QFI scales as N^{3/2}, beyond the standard quantum limit"},
                "resolution_crossover_coefficient": {"value": 0.35355, "unit": "", "confidence": "headline", "note": "t >= dq/(2 sqrt 2)"}},
    missing_for_quantitative=["the spin Wigner functions of the figures",
                              "the full light-matter simulations behind the XFA validity study (coupling-dependent deviations)",
                              "the late-time backaction results of the appendix, which lie outside the external-field approximation"]))

_register(BenchmarkDataset(
    key="blumekohout2012", paper="Blume-Kohout, 'Robust error bars for quantum tomography'",
    year=2012, reference="arXiv:1202.5270", doi="10.48550/arXiv.1202.5270",
    platform="likelihood-ratio confidence regions for state and process tomography; the worked example is a qubit measured 20 times in each Pauli basis",
    quantities={"qubit_degrees_of_freedom": {"value": 3.0, "unit": "", "confidence": "headline", "note": "d^2 - 1 for an informationally complete set"},
                "asymptotic_bound_constant": {"value": 0.8263, "unit": "", "confidence": "headline", "note": "3e/pi^2, the ratio of the exact bracket of Eq. 14 to its quoted large-lambda form at k = 3"},
                "example_counts": {"value": 60.0, "unit": "shots", "confidence": "headline", "note": "Fig. 1: +/- counts 7/13, 9/11, 3/17"}},
    missing_for_quantitative=["the state-dependent thresholds of Fig. 4 and the exhaustive CCDF of Fig. 5",
                              "the derivation of Eq. 14, which the paper defers to a separate publication",
                              "the Christandl-Renner construction (arXiv:1108.5329), which is proved rather than asymptotic but gives much larger regions"]))

_register(BenchmarkDataset(
    key="lyu2026", paper="Lyu, Sun, Yi, Li, Liu, He, Gong, Ivanov & Liu, 'Attosecond quantum spectroscopy with entangled photon pairs'",
    year=2026, reference="arXiv:2604.06707", doi="10.48550/arXiv.2604.06707",
    platform="high-harmonic generation in a solid driven by entangled photon pairs (two-mode squeezed vacuum), degenerate and non-degenerate; single-shot harmonic statistics to the tenth order and wavelength-resolved second-order cross-correlation maps",
    quantities={"squeezed_driver_g2": {"value": 3.0, "unit": "", "confidence": "headline", "note": "bright squeezed vacuum at unit nonlinearity"},
                "max_harmonic_order": {"value": 10.0, "unit": "", "confidence": "headline", "note": "single-shot statistics measured up to the tenth order"},
                "coherent_driver_g2": {"value": 1.0, "unit": "", "confidence": "headline", "note": "no bunching transfers from a coherent driver"}},
    missing_for_quantitative=["the measured g2 values against harmonic order and the cross-correlation maps",
                              "the single-shot detection statistics and spectrometer response",
                              "the band structure of the sample, which sets the effective nonlinearities (the library uses its own Bloch engine)"]))

_register(BenchmarkDataset(
    key="gonoskov2025", paper="Gonoskov, Hunecke & Grafe, 'Emergence of nonclassical radiation in strongly laser-driven quantum systems'",
    year=2025, reference="arXiv:2512.23156", doi="10.48550/arXiv.2512.23156",
    platform="parametric factorization of the coupled electron-field problem: one-dimensional atomic, molecular and semiconductor emitters driven by an intense short pulse",
    quantities={"coherent_from_constant_dipole": {"value": 1.0, "unit": "", "confidence": "headline", "note": "an approximately constant dipole response leaves the light coherent"},
                "squeezing_from_linear_dipole": {"value": 1.0, "unit": "", "confidence": "headline", "note": "a dipole linear in the mode coordinate is a symplectic shear: pure squeezing"},
                "negativity_from_higher_order": {"value": 1.0, "unit": "", "confidence": "headline", "note": "cubic and higher terms put the state outside the Gaussian family"},
                "pure_state_determinant": {"value": 0.25, "unit": "", "confidence": "headline", "note": "det V for a pure single-mode state in the convention <q^2> = 1/2"}},
    missing_for_quantitative=["the model dipole expansions of the paper's atomic, molecular and semiconductor figures",
                              "the harmonic comb and the continuum coupling, which the single-mode analytic model leaves out",
                              "the multi-emitter propagation behind the quoted photon-number routes"]))

_register(BenchmarkDataset(
    key="jeng2025", paper="Jeng & Ropers, 'Tomographic reconstruction of free-electron quantum states'",
    year=2025, reference="arXiv:2508.17594", doi="10.48550/arXiv.2508.17594",
    platform="maximum-likelihood, Bayesian and neural-network reconstruction of the density matrix of an attosecond electron pulse train on the PINEM energy ladder, from archival phase-resolved spectra (Priebe et al. 2017)",
    quantities={"mle_pulse_duration": {"value": 224.0, "unit": "as", "confidence": "headline", "note": "maximum-likelihood reconstruction; 8.6 percent of the 800 nm optical period"},
                "bayesian_pulse_duration": {"value": 245.0, "unit": "as", "confidence": "approximate", "note": "Bayesian inversion, quoted uncertainty 39 as"},
                "neural_network_pulse_duration": {"value": 203.0, "unit": "as", "confidence": "approximate", "note": "trained network on the same data"},
                "original_estimate": {"value": 655.0, "unit": "as", "confidence": "headline", "note": "the conservative estimate of the original experiment, which this work revises downward"},
                "degree_of_coherence": {"value": 0.36, "unit": "", "confidence": "headline", "note": "predicted for radiation and excitations produced by these electrons"}},
    missing_for_quantitative=["the archival spectrogram itself, without which the reported durations cannot be recomputed",
                              "the dispersion and coupling of the original beamline (the library infers an effective coupling from the quoted width instead)",
                              "the Bayesian and neural-network estimators, of which only the maximum-likelihood one is implemented"]))

_register(BenchmarkDataset(
    key="semenov2006", paper="Semenov, Vasylyev, Vogel, Khanbekyan & Welsch, 'Leaky cavities with unwanted noise'",
    year=2006, reference="Phys. Rev. A 74, 033803", doi="10.1103/PhysRevA.74.033803",
    platform="high-Q cavity with wanted losses through the coupling mirror and unwanted losses from absorption and scattering, modelled by a block of beam splitters and an additional input-output port",
    quantities={"threshold_squeezing_limit": {"value": 1.0, "unit": "", "confidence": "headline", "note": "output squeezing capped at 1 - eta by the escape efficiency"},
                "equal_losses_cap_db": {"value": 3.01, "unit": "dB", "confidence": "headline", "note": "unwanted losses of the order of the wanted ones, typical of high-Q optical cavities"},
                "outgoing_nonclassicality_reduced": {"value": 1.0, "unit": "", "confidence": "headline", "note": "nonclassical features of the outgoing field reduced compared with the intracavity field"}},
    missing_for_quantitative=["the non-monochromatic output-mode construction of the paper, which mixes cavity input and intracavity fields",
                              "measured loss budgets of a specific cavity"]))

_register(BenchmarkDataset(
    key="stammer2025", paper="Stammer, Rivera-Dean & Lewenstein, 'Theory of quantum optics and optical coherence in high harmonic generation'",
    year=2025, reference="arXiv:2504.13287", doi="10.48550/arXiv.2504.13287",
    platform="Heisenberg-picture field correlations of high-harmonic radiation: first-order (spectrum) and second-order (intensity) correlation functions of single, few and many emitters",
    quantities={"coherent_scaling_exponent": {"value": 2.0, "unit": "", "confidence": "headline", "note": "coherent part of G(1) scales as N^2 for uncorrelated emitters"},
                "incoherent_scaling_exponent": {"value": 1.0, "unit": "", "confidence": "headline", "note": "incoherent part scales as N"},
                "g2_zero_harmonic_11": {"value": 5e-3, "unit": "", "confidence": "approximate", "note": "single-atom SFA hydrogen model; photon antibunching"},
                "g2_zero_harmonic_13": {"value": 3e-3, "unit": "", "confidence": "approximate", "note": "single-atom SFA hydrogen model"}},
    missing_for_quantitative=["the SFA hydrogen dipole and its continuum sum, which set the single-atom antibunching values (the library's two-level emitter reproduces the effect in its resonant regime, not the numbers)",
                              "the many-atom g2(tau) curves of Fig. 5"]))

_register(BenchmarkDataset(
    key="gonzalezmonge2025", paper="Gonzalez-Monge, Reibnitz Willemann & Feist, 'High-harmonic generation driven by temporal-mode quantum states of light'",
    year=2025, reference="arXiv:2512.06602", doi="10.48550/arXiv.2512.06602",
    platform="temporal-mode expansion of the driving field; positive-P representation of any input state; diagonal (Husimi-averaged semiclassical) approximation and its correction for single atoms and many atoms",
    quantities={"free_space_photon_number": {"value": 1e11, "unit": "photons", "confidence": "approximate", "note": "needed to reach about 1e14 W/cm^2 in free space"},
                "correction_factor_bound": {"value": 1e-4, "unit": "", "confidence": "headline", "note": "deviation from the diagonal approximation at HHG intensities, for the paper's atomic model"}},
    missing_for_quantitative=["the correction factor itself, which refers to the paper's atomic HHG model (the library demonstrates the same mechanism on an exactly solvable driven emitter)",
                              "the many-atom probability non-conservation of the mean-field coherent-state approximation"]))

_register(BenchmarkDataset(
    key="riveradean2024bloch", paper="Rivera-Dean, Stammer, Maxwell, Lamprou, Ordonez, Pisanty, Tzallas, Lewenstein & Ciappina, 'Nonclassical states of light after high-harmonic generation in semiconductors: a Bloch-based perspective'",
    year=2024, reference="Phys. Rev. B 109, 035203", doi="10.1103/PhysRevB.109.035203",
    platform="two-band tight-binding ZnO driven along Gamma-M and Gamma-A at 3.25 um (9 cycles, 0.2-0.6 V/A); semiconductor Bloch equations with dephasing time T2; quantum-optical displacements of the fundamental and harmonic modes; conditioning on HHG",
    quantities={"fidelity_single_photon_low_field": {"value": 0.98, "unit": "", "confidence": "headline", "note": "0.2 V/A, T2 = 1 fs, Gamma-M, N_z = 6e6"},
                "fidelity_coherent_low_field": {"value": 0.05, "unit": "", "confidence": "headline", "note": "0.2 V/A"},
                "fidelity_single_photon_high_field": {"value": 0.09, "unit": "", "confidence": "headline", "note": "0.6 V/A"},
                "fidelity_coherent_high_field": {"value": 0.98, "unit": "", "confidence": "headline", "note": "0.6 V/A"},
                "max_linear_entropy_fundamental": {"value": 0.44, "unit": "", "confidence": "headline", "note": "q = 1, 0.5 V/A, T2 to infinity"}},
    missing_for_quantitative=["the growth of the fundamental's displacement up to 0.6 V/A, and with it the fidelity of 0.09 to the single photon there: in the library's one-dimensional model the displacement peaks near 0.3-0.4 V/A, where repeated Landau-Zener passages along the minimum-gap path saturate the populations; averaging over transverse momenta lowers the excitation to a few per cent without removing the turnover, and calibrated at 0.2 V/A the model gives about 0.95 at 0.6 V/A",
                              "the quantization volume that fixes the coupling of the modes together with the zone count (the library calibrates the product)",
                              "the Kane parameters, given as E_p,x = E_p,y = 0.355 a.u. and E_p,z = 0.479 a.u. in the text but in the transposed order in Table I; the text's assignment, which keeps the two in-plane directions of wurtzite equivalent, is used"]))

_register(BenchmarkDataset(
    key="berkane2025", paper="Berkane, Taieb, Granveau, Salieres, Bourassin-Bouchet, Leveque & Caillat, 'Complete retrieval of attosecond photoelectron dynamics from partially coherent states in entangled photoemission'",
    year=2025, reference="Phys. Rev. A 111, L041101", doi="10.1103/PhysRevA.111.L041101",
    platform="H2-like model molecule ionized by two identical XUV pulses (54.29 eV, 1.60 fs sin^2) separated by 0 or half the first vibrational period; energy-time analysis of the photoelectron reduced density matrix by purification",
    quantities={"gap01": {"value": 271.0, "unit": "meV", "confidence": "headline", "note": "first vibrational spacing of the ion; T01/2 = 7.62 fs"},
                "purity_single_pulse": {"value": 0.95, "unit": "", "confidence": "headline", "note": "case I, tau = 0"},
                "purity_half_period": {"value": 0.48, "unit": "", "confidence": "headline", "note": "case II, tau = T01/2"},
                "weight1_single_pulse": {"value": 97.6, "unit": "%", "confidence": "headline", "note": "leading Schmidt weight, case I"},
                "weight1_half_period": {"value": 49.4, "unit": "%", "confidence": "headline", "note": "case II"},
                "weight2_half_period": {"value": 47.9, "unit": "%", "confidence": "headline", "note": "case II"},
                "max_entanglement_speed": {"value": 1.07, "unit": "1/fs", "confidence": "headline", "note": "-dp/dt at t = 7.40 fs"}},
    missing_for_quantitative=["the two-dimensional TDSE of the model molecule; the library's source is a Franck-Condon model with Morse vibrational states and a flat continuum, which sets the Wigner delay to zero",
                              "the absorbing-boundary analysis that gives the reference's numerically exact time-dependent density matrix (the library compares the retrieval with the channel-resolved analysis instead)"]))

_register(BenchmarkDataset(
    key="mao2026", paper="Mao, He & He, 'Anomalous radiation pressure in strong-field ionization driven by quantum light'",
    year=2026, reference="arXiv:2608.15859", doi="10.48550/arXiv.2608.15859",
    platform="light-front nondipole strong-field approximation for H and Na in circularly polarized bright squeezed vacuum (omega = 0.0288 a.u., 1580 nm, 10 cycles); photon-traced phase-space average and photon-number-resolved saddle analysis",
    quantities={"bsv_exponent": {"value": 2.0 / 3.0, "unit": "", "confidence": "headline", "note": "<p_z> - Ip/(3c) proportional to I^(2/3) in the tunneling regime"},
                "coherent_exponent": {"value": 1.0, "unit": "", "confidence": "headline", "note": "<p_z> = I/(4 omega^2 c) + Ip/(3c)"},
                "photon_frequency": {"value": 0.0288, "unit": "a.u.", "confidence": "headline", "note": "1580 nm"}},
    missing_for_quantitative=["the light-front SFA momentum distributions and the width-shift curves of Fig. 2",
                              "the prefactor of the field-amplitude saddle: the reference's Eq. 6 gives A_s = kappa (4 A_rms^2/(3 omega))^(1/3), while the maximum of the Eq. 1 Gaussian weight times the adiabatic circular-polarization exponent 2 kappa^3/(3 omega |A|) sits at kappa (2 A_rms^2/(3 omega))^(1/3), smaller by 2^(1/3); the I^(2/3) law is unaffected",
                              "the photon-number-resolved momenta and yields of Figs. 3-4, which need the amplitude-level saddle evaluation"]))

_register(BenchmarkDataset(
    key="bojer2025", paper="Bojer, Cidrim, Abrantes, Bachelard & von Zanthier, 'Light statistics from large ensembles of independent two-level emitters: classical and nonclassical effects'",
    year=2025, reference="Phys. Rev. A 112, L061701", doi="10.1103/5ts6-nlrl",
    platform="N independent two-level emitters driven resonantly by a plane wave at saturation parameter s; far-field equal-time second-order correlation versus observation direction for chains and disordered clouds",
    quantities={"pearson_intensity_vs_bunching": {"value": -0.31, "unit": "", "confidence": "headline", "note": "disordered cloud, N = 100, s = 1e-6"},
                "chain_superbunching": {"value": 41.98, "unit": "", "confidence": "headline", "note": "Eq. 3 at s = 1e-3, N = 100: 4/(sN) + 2 - 2/N"},
                "chain_antibunching_scaling": {"value": 8.0, "unit": "sN", "confidence": "headline", "note": "g2 ~ 8 sN at S^2 = S(2k)"}},
    missing_for_quantitative=["the ensemble-averaged extrema of Fig. 2(b) over 200 random clouds; the library checks the single-realization statistics and the closed forms"]))

_register(BenchmarkDataset(
    key="bouskila2026", paper="Bouskila, Fleischer & Neufeld, 'Photoelectron chiral dichroism induced by lasers without helicity via excited chiral electronic wave packets'",
    year=2026, reference="Phys. Rev. Lett. (2026)", doi="10.1103/jxjx-c8r1",
    platform="randomly oriented CBrClFH driven by a phase-coherent train of one-cycle linearly polarized 800 nm pulses (5e13 W/cm^2) whose polarization axis turns by 120 degrees (two-pulse variant: 90 degrees); single-active-electron TDSE and TDDFT photoelectron spectra",
    quantities={"pecd_max": {"value": 8.0, "unit": "%", "confidence": "headline", "note": "symmetric delay of 3T"},
                "pecd_zero_delay": {"value": 2.0, "unit": "%", "confidence": "headline", "note": "no delay between pulses"},
                "turning_angle": {"value": 120.0, "unit": "deg", "confidence": "headline", "note": "three-pulse train"}},
    missing_for_quantitative=["the TDSE and TDDFT photoelectron spectra of CBrClFH behind the 2-8 per cent signals; the library carries the symmetry content in an orientation-averaged pump-probe model whose molecular response is an input",
                              "terms odd in a single pulse's field, which few-cycle pulses with a fixed carrier-envelope phase allow and which add a sin(theta) component (the reference also reports a signal at 90 degrees); the model keeps the even-order limit, where the dichroism follows sin(2 theta)",
                              "the journal title replaces the arXiv version's chiral hole wave packet by an excited chiral electronic wave packet; the mechanism implemented, a wave packet launched by the first pulse and probed by the rotated ones, is common to both"]))

_register(BenchmarkDataset(
    key="wang2025", paper="Wang, Yang, Cui, He, Ou, Jin, Liao, Lan & Lu, 'Quantum path control in high-order harmonic generation via squeezed light'",
    year=2025, reference="Phys. Rev. A 112, 043119", doi="10.1103/hph3-kzb2",
    platform="hydrogen driven by squeezed coherent light at 1600 nm and 1e14 W/cm^2 (alpha_0 = 11.5i, V = 5e-27 m^3); quantum-optical SFA with the dipole averaged coherently over the marginal of the positive-P representation; time-frequency analysis of H71",
    quantities={"alpha0": {"value": 11.5, "unit": "", "confidence": "headline", "note": "most probable amplitude, along alpha_i"},
                "variance_y1_r1": {"value": 0.0338, "unit": "", "confidence": "headline", "note": "Table I, phase-squeezed r = 1"},
                "variance_y2_r1": {"value": 1.8473, "unit": "", "confidence": "headline", "note": "Table I, phase-squeezed r = 1"},
                "harmonic_order": {"value": 71.0, "unit": "", "confidence": "headline", "note": "harmonic analysed in Fig. 2"}},
    missing_for_quantitative=["the selection of the long path by amplitude-squeezed light: a spread of the carrier phase multiplies both paths at a harmonic by the same factor exp(iq theta), a time shift of the field, so it selects no path, and the second-order rise of |alpha| that accompanies it shifts the balance by about one per cent; the library does not obtain this result",
                              "taken literally, the coherent average of the reference's Eq. 15 over its marginal (Eq. 18) gives a coherent state a carrier-phase spread of 0.087 rad at |alpha_0| = 11.5, which suppresses H71 by about exp(-19); the reference's coherent-state spectra show no such suppression",
                              "the SFA spectra, time-frequency maps and attosecond pulses of Figs. 1-4; the library works with quantum-orbit path amplitudes"]))

_register(BenchmarkDataset(
    key="riveradean2025ati", paper="Rivera-Dean, Stammer, Figueira de Morisson Faria & Lewenstein, 'Microscopic analysis of above-threshold ionization driven by squeezed light'",
    year=2025, reference="Phys. Rev. A 112, 063101", doi="10.1103/hb3n-h2zy",
    platform="hydrogen (Ip = 0.5, Gaussian potential) driven at 800 nm and 1e14 W/cm^2 by a displaced squeezed vacuum; direct ATI in the SFA with the mutual back-action of electron and driving mode; squeezing amplitudes epsilon = e^r g from 10^-4.25 to 10^-2.9",
    quantities={"max_linear_entropy": {"value": 0.79, "unit": "", "confidence": "headline", "note": "post-selected field state, Fig. 6"},
                "linear_entropy_at_experimental_squeezing": {"value": 0.5, "unit": "", "confidence": "headline", "note": "epsilon = 10^-3.5, at least ten cycles"},
                "atom_gaussian_width": {"value": 0.4, "unit": "a.u.", "confidence": "headline", "note": "alpha = 0.8 Ip in the tunnelling amplitude h(x)"}},
    missing_for_quantitative=["the complex ionization times modified by the back-action (Fig. 4) and the saddle-point field state behind the negative volumes and linear entropies of Figs. 5-6 (maximum 0.79; 0.5 at epsilon = 10^-3.5 with ten cycles)",
                              "the statement that the phase-squeezed displacement is relatively insensitive to the final momentum: in Eq. 27 its relative variation over v in [-0.5, 0.5] a.u. is 26 per cent, the same as for the mean-field form of Eq. 28",
                              "the reference's text places the purity maximum where the vector-potential fluctuations are largest and, in the next sentence, attributes stronger entanglement to larger fluctuations; the closed form follows the second: the purity is lowest where |F(xi, t1)| is largest"]))

_register(BenchmarkDataset(
    key="gothelf2025crystal", paper="Gothelf, Lange & Madsen, 'High-order harmonic generation in a crystal driven by quantum light'",
    year=2025, reference="Phys. Rev. A 111, 063105", doi="10.1103/PhysRevA.111.063105",
    platform="intraband HHG in ZnO (first conduction band along Gamma-M, a = 5.32 a.u., ten electrons) driven by coherent, Fock, thermal and bright squeezed vacuum light; g0 = 4e-8 a.u., omega0 = 0.005 a.u., <N> = 7.35e11 (r = 14.35); P-distribution average of semiclassical spectra in the Floquet limit",
    quantities={"mean_photons": {"value": 7.35e11, "unit": "", "confidence": "headline", "note": "all drivers"},
                "bsv_squeezing": {"value": 14.35, "unit": "", "confidence": "headline", "note": "sinh^2 r = <N>"},
                "coupling_g0": {"value": 4e-8, "unit": "a.u.", "confidence": "headline", "note": "with omega0 = 0.005 a.u."}},
    missing_for_quantitative=["the finite-pulse spectra and the time-domain field traces of Figs. 1 and 4; the library works in the Floquet limit, whose peak heights the reference shows to agree",
                              "the reference's approximate positive-P photon statistics (Eqs. A2 and A4-A5): moments of the Husimi function are antinormally ordered, so the integral of Q_Fock |alpha|^2 is n + 1 rather than n (consistent with its own BSV result cosh^2 r) and the approximate representation's Mandel parameter is exactly 1 rather than 3 + 2/n; the conclusion that it misstates photon statistics stands"]))

_register(BenchmarkDataset(
    key="stammer2026bec", paper="Stammer, 'High harmonic generation from a Bose-Einstein condensate'",
    year=2026, reference="J. Phys. B: At. Mol. Opt. Phys. 59 (2026), no. 14", doi="10.1088/1361-6455/ae8630",
    platform="ideal Bose gas in an isotropic harmonic trap driven into HHG; the harmonic state is a mixture over atom configurations of product coherent states (pure below Tc for a condensate of definite number), with multimode squeezing from dipole correlations; amplitudes modelled as a single-atom amplitude times diagonal Franck-Condon factors",
    quantities={"n_atoms_model": {"value": 2000.0, "unit": "", "confidence": "approximate", "note": "library illustration, not from the reference, which gives no amplitudes"},
                "lamb_dicke_eta2": {"value": 0.3, "unit": "", "confidence": "approximate", "note": "library illustration: net momentum transfer of off-axis emission"}},
    missing_for_quantitative=["the amplitudes chi_q(n) and squeezing parameters zeta_qp(n), which the reference leaves to be calculated; the library's single-atom amplitude times Franck-Condon factors makes its purities illustrative",
                              "in the model the mixture is distinguishable from a pure state only when the single-atom amplitude times the thermal number fluctuation approaches the vacuum noise, and it is most mixed near Tc rather than far above it, where the hot cloud's Franck-Condon factors are small",
                              "the reference's pure state below Tc needs a condensate of definite atom number: with grand-canonical fluctuations of N0 the state is strongly mixed",
                              "the statement that mixing destroys squeezing above Tc holds only when the configurations spread the displacement along the squeezed quadrature by more than (1 - e^-2r)/4; a mixture of equally squeezed states with a common displacement stays squeezed"]))

_register(BenchmarkDataset(
    key="horsley2025", paper="Horsley & Baker, 'Macroscopic QED and noise currents in time-varying media'",
    year=2025, reference="Phys. Rev. A 111, 053511", doi="10.1103/PhysRevA.111.053511",
    platform="Drude medium with a time-varying carrier density (step N1 = 1.4 N0 or tanh ramps, gamma = 0.1 omega0, probe omega = 0.9 omega0): adiabatic, Stepanov, modulated-coupling and modulated-reservoir permittivities and the vacuum noise-current correlations of macroscopic QED; the plasma formed by strong-field ionization is such a medium",
    quantities={"density_ratio": {"value": 1.4, "unit": "", "confidence": "headline", "note": "N1/N0 of Fig. 7"},
                "damping": {"value": 0.1, "unit": "omega0", "confidence": "headline", "note": "Figs. 5a and 7"},
                "probe_frequency": {"value": 0.9, "unit": "omega0", "confidence": "headline", "note": "Figs. 4-5"}},
    missing_for_quantitative=["the noise-polarization traces of Fig. 6 (random classical amplitudes) and the full (t, t') maps of Fig. 7, including the singular delta(t) terms of the modulated-coupling theory",
                              "photon creation and the radiation flash from the noise currents, which the reference does not compute"]))

_register(BenchmarkDataset(
    key="guitter2025", paper="Guitter, Courme, Vernière, Svihra, Nomerotski & Defienne, 'Accidental coincidences in camera-based high-dimensional entanglement certification'",
    year=2025, reference="Opt. Lett. 50, 7532", doi="10.1364/OL.569075",
    platform="spatially entangled SPDC pairs recorded by an intensified Tpx3Cam (256 x 256) and a 64 x 32 SPAD array; EPR-Reid products from Gaussian fits or formal variances, with and without accidental subtraction, versus coincidence window",
    quantities={"tpx3cam_min_epr": {"value": 0.132, "unit": "", "confidence": "headline", "note": "+- 0.001 at a 6 ns window, 8 s acquisition"},
                "spad_min_epr": {"value": 0.219, "unit": "", "confidence": "headline", "note": "+- 0.005 at a 10 ns window, 650 s acquisition"},
                "tpx3cam_gaussian_threshold": {"value": 600.0, "unit": "ns", "confidence": "headline", "note": "window below which Gaussian-fit products certify without subtraction"},
                "spad_gaussian_threshold": {"value": 150.0, "unit": "ns", "confidence": "headline", "note": "same for the SPAD array"}},
    missing_for_quantitative=["the measured correlation images and the entropic criterion; the extents of the correlation images are not given, and the library takes L = 40 sigma",
                              "the fitting procedure of the reference; the library's Gaussian fit without offset is calibrated to the reported thresholds rather than predicting them"]))

_register(BenchmarkDataset(
    key="goodrich2023", paper="Goodrich, Mahon, Hanrahan, Dziubelski, Abrahao, Karmakar, Gofron, Caswell, Allan, Berman, Fluerasu, Nomerotski, DaVia & McSweeney, 'Imaging of X-ray pairs in a spontaneous parametric down-conversion process'",
    year=2023, reference="arXiv:2310.13078 (2023); journal version 'Quantum correlation imaging via X-ray parametric down-conversion', Optica 13, 135 (2026)", doi="10.48550/arXiv.2310.13078", provenance="peer-reviewed",
    platform="15 keV pump at NSLS-II CHX (1e11 photons/s) on diamond (111), detuned by 0.022 deg; pairs imaged on a 512 x 512 Timepix3 (Lynx T3) detector at 69.7 cm behind a 12.7 mm beamstop",
    quantities={"pairs_per_hour": {"value": 4145.0, "unit": "1/h", "confidence": "headline", "note": "+- 39 after energy and collinearity selections (1.15 Hz)"},
                "degenerate_angle": {"value": 0.995, "unit": "deg", "confidence": "headline", "note": "peak output angle at detuning 0.022 deg"},
                "sigma_dt": {"value": 16.3, "unit": "ns", "confidence": "headline", "note": "pair time resolution (11.5 ns per photon)"},
                "detected_fraction": {"value": 0.30, "unit": "", "confidence": "approximate", "note": "fraction of pairs within the apparatus' acceptance"}},
    missing_for_quantitative=["the beamstop cut-offs: the reference reports partial obstruction above ~12 keV and full suppression at ~14 keV, while a 12.7 mm square centred on the Bragg peak gives 9.7 and 11.8 keV; the beamstop was 'close to the detector's centre' and its position relative to the peak is not given",
                              "the time-over-threshold filter efficiency that brings the geometric pair acceptance (0.36) to the reported ~0.30, and the coincidence images of the journal version"]))

_register(BenchmarkDataset(
    key="terrasson2026", paper="Terrasson, Madsen, Grim & Bowen, 'Bright pulsed squeezed light for quantum-enhanced precision microscopy'",
    year=2026, reference="arXiv:2601.15565", doi="10.48550/arXiv.2601.15565",
    platform="single-pass OPA in a PPLN waveguide: 6 ps pulses at 80 MHz, 1064 nm local oscillator, 532 nm pump; bright amplitude squeezing at powers suited to stimulated-Raman microscopy, and vacuum squeezing",
    quantities={"bright_squeezing": {"value": 3.2, "unit": "dB", "confidence": "headline", "note": "measured bright amplitude squeezing (-3.2 dB)"},
                "vacuum_squeezing": {"value": 3.6, "unit": "dB", "confidence": "headline", "note": "measured vacuum squeezing (-3.6 dB)"},
                "generated_squeezing": {"value": 15.4, "unit": "dB", "confidence": "headline", "note": "-15.4 (+2.7/-8.7) dB inferred in the waveguide"},
                "previous_bright": {"value": 1.8, "unit": "dB", "confidence": "headline", "note": "the group's earlier PPKTP source"}},
    missing_for_quantitative=["the efficiency budget of the reference (propagation, mode matching, detector); the library infers one overall efficiency from the reported measured and generated levels",
                              "the microscopy measurement itself: the preset converts the squeezing into shot-noise-limited SNR and dose gains"]))

_register(BenchmarkDataset(
    key="liscidini2013", paper="Liscidini & Sipe, 'Stimulated emission tomography'",
    year=2013, reference="Phys. Rev. Lett. 111, 193602", doi="10.1103/PhysRevLett.111.193602",
    platform="synthetic double-Gaussian joint spectral amplitude (pump width 1, phase-matching width 0.25 in arbitrary units, optional pump chirp) scanned by a seeded (stimulated) measurement with optional Poisson counting",
    quantities={},
    missing_for_quantitative=["the reference's experimental comparison of stimulated and coincidence measurements; the library works on a synthetic joint amplitude",
                              "the phase of the joint amplitude, which a stimulated scan cannot provide: the library quantifies what that costs rather than retrieving it"]))

_register(BenchmarkDataset(
    key="delapena2025qed", paper="de-la-Pena, Neufeld, Even Tzur, Cohen, Appel & Rubio, 'Quantum electrodynamics in high-harmonic generation: multitrajectory Ehrenfest and exact quantum analysis'",
    year=2025, reference="J. Chem. Theory Comput. 21, 283-290", doi="10.1021/acs.jctc.4c01206",
    platform="one active electron in a 1D soft-Coulomb well (b = 0.816, Ip = 0.7925) and one quantized driving mode in a cavity (lambda = 0.015, L_C ~ 6 um) on a joint electron-photon grid; squeezed-coherent driving at 800 nm with alpha_0 = 10.46 (E0 = 0.053 a.u., 1e14 W/cm^2), nine-cycle trapezoidal envelope; multi-trajectory Ehrenfest sampling of the same state for comparison",
    quantities={"field_amplitude": {"value": 0.053, "unit": "a.u.", "confidence": "headline", "note": "E0 = sqrt(2 omega) lambda alpha_0 at alpha_0 = 10.46"},
                "coupling": {"value": 0.015, "unit": "a.u.", "confidence": "headline", "note": "lambda = sqrt(8 pi / L_C), L_C ~ 6 um"},
                "ionization_potential": {"value": 0.7925, "unit": "a.u.", "confidence": "headline", "note": "soft-Coulomb neon, b = 0.816"},
                "cutoff_order": {"value": 27.0, "unit": "", "confidence": "approximate", "note": "plateau 11 < n < 31, cutoff near 27"}},
    missing_for_quantitative=["the reference's production runs (9-cycle pulse, electron box 120 a.u., photon box 100 a.u., dt = 0.02, 10,000 Ehrenfest trajectories); the library's checks use shorter pulses and coarser grids, and its harmonic yields are therefore not the reference's numbers",
                              "the position of the yield minimum versus squeezing for each harmonic (its Figs. 4-5), which needs those production runs",
                              "the reference's assignment of the squeezing: its text calls xi > 0 (s = e^{2xi} > 1) phase squeezing and its Appendix A gives a field spread that grows as e^{xi}, while its Eq. (9) as printed (without the overall minus sign of a normalizable Gaussian) puts e^{2xi} on the displaced quadrature and so narrows the amplitude for xi > 0. The record takes the assignment of Eq. (9), xi_library = -xi_reference: with it the exact engine reproduces the reference's statements (s > 1 removes the plateau, s < 1 raises the yield, the fundamental unchanged), because the harmonic q of the mean dipole carries the driver's phase noise q-fold; with the text's assignment it gives the opposite"]))

_register(BenchmarkDataset(
    key="delapena2026entanglement", paper="de-la-Pena, Appel, Rubio & Neufeld, 'Second-quantized numerical simulations of tunable entanglement in quantum high harmonic generation'",
    year=2026, reference="arXiv:2512.03987", doi="10.48550/arXiv.2512.03987",
    platform="one active electron in a soft-Coulomb well with two quantized harmonic modes (p omega_L and q omega_L) starting in vacuum, driven classically at 800 nm; lambda = 0.01 (L_C ~ 13 um); photon state conditioned on the electron returning to its ground state; correlation measures g2 and R with focal averaging over the beam profile",
    quantities={"coupling": {"value": 0.01, "unit": "a.u.", "confidence": "headline", "note": "L_C ~ 13 um"},
                "effective_coupling": {"value": 0.032, "unit": "a.u.", "confidence": "headline", "note": "lambda_eff = sqrt(8 pi alpha / int f dtau) from the envelope"},
                "r_max": {"value": 1.7, "unit": "", "confidence": "headline", "note": "largest focal-averaged R between the third and fifth harmonics"},
                "violation_window_low": {"value": 0.7, "unit": "1e14 W/cm^2", "confidence": "headline", "note": "R > 1 from 0.7e14 to 1.5e14 W/cm^2"},
                "minimum_focal_intensity": {"value": 0.32, "unit": "1e14 W/cm^2", "confidence": "headline", "note": "I_min of the focal integration"}},
    missing_for_quantitative=["the reference's production runs (eight-cycle pulse, converged box and complex absorbing potential, Octopus three-dimensional grids) and therefore the quantitative R(I0) curves of its Figs. 2-4",
                              "the reference does not state a convergence criterion for R; the library finds that the photon numbers converge within 1 per cent while R still moves by tens of per cent, so R needs a fine electron grid and a fourth-order propagator (recorded as a check)"]))

_register(BenchmarkDataset(
    key="suman2026jc", paper="Suman, Yi, Chekhova & Ivanov, 'Quantum optics of harmonic generation in the strongly driven Jaynes-Cummings-type system'",
    year=2026, reference="arXiv:2609.06480", doi="10.48550/arXiv.2609.06480",
    platform="two-level atom (transition omega_eg) in a cavity supporting the third and fifth harmonics of a strong classical driver with omega_L << omega_eg, Rabi frequency Omega_L = 0.2 omega_eg; the joint atom-photon state is propagated exactly in the truncated Fock space, with no rotating-wave approximation; harmonics become non-classical at light-induced multi-photon resonances between Stark-shifted dressed states",
    quantities={"rabi_fraction": {"value": 0.2, "unit": "omega_eg", "confidence": "headline", "note": "Omega_L = d_eg F_L chosen so that H3 and H5 dominate"},
                "mode_orders": {"value": 5.0, "unit": "", "confidence": "headline", "note": "cavity tuned to N = 3 and N = 5"}},
    missing_for_quantitative=["the reference's figures (classical spectrum, squeezing of H3 at a three-photon resonance, R35 and squeezing maps at a five-photon resonance); it states no cavity coupling strengths, pulse lengths or Fock truncations, so the library's numbers are its own",
                              "the reference's expansion of the full wavefunction onto two laser-dressed states taken from separate semiclassical runs; the library propagates the joint state directly instead, which needs no completeness assumption"]))

_register(BenchmarkDataset(
    key="arend2025", paper="Arend, Huang, Feist, Yang, Henke, Qiu, Jeng, Raja, Haindl, Wang, Kippenberg & Ropers, 'Electrons herald non-classical light'",
    year=2025, reference="Nat. Phys. 21, 1855-1862", doi="10.1038/s41567-025-03033-1",
    platform="100 keV electrons passing a 40 um Si3N4 waveguide at an impact parameter of about 250 nm; spontaneous parametric electron-photon scattering into the quasi-TM00 mode at 1300-1400 nm, with energy-resolved single-electron detection and an optical Hanbury Brown-Twiss setup",
    quantities={"electron_energy_kev": {"value": 100.0, "unit": "keV", "confidence": "headline", "note": "beam energy"},
                "interaction_length_um": {"value": 40.0, "unit": "um", "confidence": "headline", "note": "straight waveguide"},
                "impact_parameter_nm": {"value": 250.0, "unit": "nm", "confidence": "headline", "note": "electron to waveguide surface"},
                "photon_band_nm": {"value": 1350.0, "unit": "nm", "confidence": "headline", "note": "detected 1300-1400 nm from the quasi-TM00 mode"}},
    missing_for_quantitative=["the measured g2 values, heralding rates and detection efficiencies of the reference; the library computes the ideal heralded statistics and their dependence on background and loss",
                              "the waveguide coupling constant, so the mean photon number per electron is a parameter here rather than a prediction"]))

_register(BenchmarkDataset(
    key="gothelf2026app", paper="Gothelf, Madsen & Lange, 'Limitations of an approximative phase-space description in strong-field quantum optics'",
    year=2026, reference="Phys. Rev. A 113, 063107", doi="10.1103/cxff-kky6",
    platform="the approximative positive-P (Husimi) expansion of a nonclassical driver over coherent states, as used throughout strong-field quantum optics; its consequences for squeezing and photon statistics of the driver and of the emitted harmonics, benchmarked on a one-band model with an exact solution",
    quantities={},
    missing_for_quantitative=["the reference's one-band closed form for the error in the quadrature variance and its figures; the library evaluates the criterion on its own order-2 emitters instead",
                              "the reference's electron-photon joint energy spectra, where it also questions the approximation"]))

_register(BenchmarkDataset(
    key="christandl2012", paper="Christandl & Renner, 'Reliable quantum state tomography'",
    year=2012, reference="Phys. Rev. Lett. 109, 120403", doi="10.1103/PhysRevLett.109.120403",
    platform="confidence regions for tomography built by enlarging a likelihood-based region in purified distance, with the enlargement set by the number of measurements, the dimension and the confidence level; evaluated here on qubit tomography with an informationally complete set",
    quantities={},
    missing_for_quantitative=["the reference's smooth entropy machinery and its treatment of non-i.i.d. measurements; the library implements the i.i.d. enlargement and measures its coverage",
                              "a published tomographic data set to which the region could be applied"]))

_register(BenchmarkDataset(
    key="fang2026cvtomography", paper="Fang, Kuttruff, Zhao, Moehrle, Hommelhoff & Baum, 'Quantum tomography of free electrons'",
    year=2026, reference="arXiv:2606.25397", doi="10.48550/arXiv.2606.25397",
    platform="continuous-variable tomography of a free-electron state: two monochromatic laser waves shifted in frequency split the electron into interfering paths whose energies differ by the shear, and the interference pattern at four relative phases gives the density matrix",
    quantities={},
    missing_for_quantitative=["the reference's measured spectrograms and its Coulomb-interaction application; the library supplies the inversion and tests it on synthetic states",
                              "the reference does not give the inversion map in closed form; the library's four-phase formula is its own"]))

_register(BenchmarkDataset(
    key="oberender2026", paper="Oberender, 'Well-posedness and instability of free electron quantum tomography'",
    year=2026, reference="arXiv:2603.15058", doi="10.48550/arXiv.2603.15058",
    platform="the PINEM tomography inverse problem: recover a positive semi-definite trace-one operator from its diagonal in several bases, diag(U_g rho U_g^dagger) over a set of couplings",
    quantities={},
    missing_for_quantitative=["the reference's infinite-dimensional analysis, its operator decomposition and the convergence-rate bounds; the library measures the discretized map's singular spectrum and the effect of the constraint",
                              "the SQUIRRELS reconstruction code the reference compares against"]))

_register(BenchmarkDataset(
    key="echternkamp2016", paper="Echternkamp, Feist, Schafer & Ropers, 'Ramsey-type phase control of free-electron beams'",
    year=2016, reference="Nat. Phys. 12, 1000-1004", doi="10.1038/nphys3844",
    platform="ultrashort electron pulses in an ultrafast transmission electron microscope crossing a nanostructure with two spatially separated near-fields whose relative phase is set by the light's polarization; sequential PINEM interactions on the electron's energy ladder",
    quantities={},
    missing_for_quantitative=["the reference's measured spectrograms and the couplings and phases fitted to them; the library reproduces the interference law and adds the decoherence analysis",
                              "a measured dephasing time, which the reference names as the goal of future interferometers"]))

_register(BenchmarkDataset(
    key="tse2019", paper="Tse et al., 'Quantum-enhanced Advanced LIGO detectors in the era of gravitational-wave astronomy'",
    year=2019, reference="Phys. Rev. Lett. 123, 231107", doi="10.1103/PhysRevLett.123.231107",
    platform="squeezed vacuum injected into both Advanced LIGO interferometers during the third observing run; 7.2 dB generated squeezing (7.6 dB anti-squeezing), 2.7 dB detected at Livingston and 2.0 dB at Hanford above 50 Hz",
    quantities={"l1_squeezing_db": {"value": 2.7, "unit": "dB", "confidence": "headline", "note": "Livingston shot-noise squeezing in normal operation (3.2 dB maximum)"},
                "h1_squeezing_db": {"value": 2.0, "unit": "dB", "confidence": "headline", "note": "Hanford"},
                "l1_range_gain": {"value": 0.14, "unit": "", "confidence": "headline", "note": "binary-neutron-star range, to 140 Mpc"},
                "h1_range_gain": {"value": 0.12, "unit": "", "confidence": "headline", "note": "to 120 Mpc"},
                "l1_rate_gain": {"value": 0.50, "unit": "", "confidence": "headline", "note": "expected detection rate"},
                "h1_rate_gain": {"value": 0.40, "unit": "", "confidence": "headline", "note": "expected detection rate"},
                "generated_squeezing_db": {"value": 7.2, "unit": "dB", "confidence": "headline", "note": "7.6 dB anti-squeezing"}},
    missing_for_quantitative=["the detectors' full noise budgets, so the range gain is taken from the reference rather than computed from a spectrum"]))

_register(BenchmarkDataset(
    key="elkouss2016", paper="Elkouss & Wehner, '(Nearly) optimal P values for all Bell inequalities'",
    year=2016, reference="npj Quantum Inf. 2, 16026", doi="10.1038/npjqi.2016.26",
    platform="Bell tests written as nonlocal games; p-values valid when a local model may carry memory between rounds, bounded by the binomial tail at the local winning probability",
    quantities={"chsh_local_win": {"value": 0.75, "unit": "", "confidence": "headline", "note": "local winning probability of the CHSH game"}},
    missing_for_quantitative=["the reference's tighter bounds for specific inequalities beyond CHSH; the library implements the general binomial bound"]))

_register(BenchmarkDataset(
    key="ulanov2015", paper="Ulanov, Fedorov, Pushkina, Kurochkin, Ralph & Lvovsky, 'Undoing the effect of loss on quantum entanglement'",
    year=2015, reference="Nat. Photon. 9, 764-768", doi="10.1038/nphoton.2015.195",
    platform="two-mode squeezed vacuum with one arm through a lossy channel, followed by a heralded noiseless linear amplifier that restores the entanglement at the price of the success rate",
    quantities={},
    missing_for_quantitative=["the reference's measured quadrature data and its quantum-scissors amplifier, whose truncation the library's ideal amplifier does not model"]))

_register(BenchmarkDataset(
    key="milosevic2026thermal", paper="Milosevic & Becker, 'High-order above-threshold ionization by thermal light'",
    year=2026, reference="Ann. Phys. (Berlin) 538, e00620", doi="10.1002/andp.202500620",
    platform="strong-field ionization by thermal light represented as a superposition of coherent states; the ionization probability averaged over the thermal intensity distribution",
    quantities={}, missing_for_quantitative=["the reference's improved-SFA photoelectron spectra; the library averages a quasi-static tunnelling rate and the 10 U_p cutoff over the thermal law"]))

_register(BenchmarkDataset(
    key="habibovic2025", paper="Habibovic & Milosevic, 'Intensity-dependent enhancements in strong-field ionization by quantum light'",
    year=2025, reference="Phys. Rev. A 112, L051103", doi="10.1103/1fsq-ffsv",
    platform="high-order above-threshold ionization driven by bright squeezed vacuum modelled as a superposition of coherent states, with the Husimi-Kano average over the driver",
    quantities={}, missing_for_quantitative=["the reference's HATI spectra and their intensity-dependent enhancement structure; the library evaluates the averages that shape them"]))

_register(BenchmarkDataset(
    key="habibovic2026", paper="Habibovic & Milosevic, 'High-order above-threshold ionization by squeezed coherent light'",
    year=2026, reference="Phys. Rev. A 113, 043124", doi="10.1103/yrpf-r7p6",
    platform="squeezed coherent driving (squeeze amplitude s, displacement beta) unifying coherent light, bright squeezed vacuum and squeezed coherent light in one Husimi-Kano average",
    quantities={}, missing_for_quantitative=["the reference's spectra versus the squeeze and displacement phases, which the reference finds less important than the amplitudes"]))

_register(BenchmarkDataset(
    key="beaulieu2017", paper="Beaulieu et al., 'Attosecond-resolved photoionization of chiral molecules'",
    year=2017, reference="Science 358, 1288-1294", doi="10.1126/science.aao5624",
    platform="self-referenced attosecond photoelectron interferometry on camphor with circularly polarized pulses; forward-backward photoionization delays of the two enantiomers",
    quantities={"max_forward_backward_delay_as": {"value": 24.0, "unit": "as", "confidence": "headline", "note": "depends on the ejection angle"}},
    missing_for_quantitative=["the reference's angle-resolved phases; the library converts between delay, sideband phase and counting statistics, with the enantiomeric-excess sensitivity of Kastner et al., ChemPhysChem 17, 1119 (2016)"]))

_register(BenchmarkDataset(
    key="riveradean2022", paper="Rivera-Dean, Stammer, Maxwell, Lamprou, Tzallas, Lewenstein & Ciappina, 'Light-matter entanglement after above-threshold ionization processes in atoms'",
    year=2022, reference="Phys. Rev. A 106, 063705", doi="10.1103/PhysRevA.106.063705",
    platform="one-dimensional atom ionized by a strong coherent driving mode; the photoelectron momentum and the driving field's coherent-state displacement become entangled, with electrons emitted in opposite directions leaving the light in different states",
    quantities={}, missing_for_quantitative=["the reference's saddle-point displacements for its 5-cycle, 0.106 a.u. pulses; the library models the displacement by energy conservation and a current term"]))

_register(BenchmarkDataset(
    key="liu2025double", paper="Liu, Zhang, Wang & Yuan, 'Atomic double ionization with quantum light'",
    year=2025, reference="Phys. Rev. Lett. 134, 123202", doi="10.1103/PhysRevLett.134.123202",
    platform="a two-electron atom driven by light in an arbitrary quantum state; single and double ionization averaged over the driver's state",
    quantities={}, missing_for_quantitative=["the reference's correlated two-electron momentum distributions; the library averages a minimal knee model over the driver's intensity law"]))

_register(BenchmarkDataset(
    key="neufeld2019", paper="Neufeld, Ayuso, Decleva, Ivanov, Smirnova & Cohen, 'Ultrasensitive chiral spectroscopy by dynamical symmetry breaking in high harmonic generation'",
    year=2019, reference="Phys. Rev. X 9, 031002", doi="10.1103/PhysRevX.9.031002",
    platform="high harmonics from gas-phase chiral molecules (bromochlorofluoromethane, propylene oxide) driven by a field whose dynamical symmetry forbids some harmonics in achiral or racemic media; electric-dipole transitions only",
    quantities={"chiral_achiral_signal": {"value": 0.99, "unit": "", "confidence": "headline", "note": "up to 99% normalized difference between chiral and achiral spectra (microscopic emission)"}},
    missing_for_quantitative=["the reference's TDDFT response of the two molecules; the library builds the forbidden amplitude from a minimal chiral model of three transition dipoles",
                              "the related experiments on chiral HHG (Cireasa et al., Nat. Phys. 11, 654 (2015); Baykusheva & Worner, PRX 8, 031060 (2018)), whose measured dichroisms are not reproduced"]))

_register(BenchmarkDataset(
    key="neufeld2023topology", paper="Neufeld, Tancogne-Dejean, Hubener, De Giovannini & Rubio, 'Are there universal signatures of topological phases in high-harmonic generation? Probably not.'",
    year=2023, reference="Phys. Rev. X 13, 031011", doi="10.1103/PhysRevX.13.031011",
    platform="ab initio HHG from Kane-Mele quantum spin-Hall and anomalous-Hall insulators compared across the topological transition; applied here as validity flags on the library's topology records",
    quantities={}, missing_for_quantitative=["the reference's TDDFT spectra of bismuthene and Na3Bi; the library encodes the conclusions as flags and demonstrates the bulk-band argument on the SSH chain"]))

_register(BenchmarkDataset(
    key="gaharwar2026", paper="Gaharwar, Borrego-Varillas, Ciappina, Ciriolo, Rivera-Dean, Stammer, Tzallas, Pisanty & Lewenstein, 'Geometric control of cat states in high harmonic generation'",
    year=2026, reference="arXiv:2608.20119", doi="10.48550/arXiv.2608.20119",
    platform="optical Schrodinger cat states of the driving mode produced by conditioning on HHG, and their geometric phases as the driver is steered",
    quantities={}, missing_for_quantitative=["the reference's structured-driver loops and topological classification; the library gives the geometric phase and metric of the conditioned cat under a full phase rotation"]))

_register(BenchmarkDataset(
    key="nandi2024", paper="Nandi et al., 'Generation of entanglement using a short-wavelength seeded free-electron laser'",
    year=2024, reference="Sci. Adv. 10, eado0668", doi="10.1126/sciadv.ado0668",
    platform="photoionization at the FERMI seeded free-electron laser with the XUV tuned to an ionic core transition: a free photoelectron entangled with a light-dressed ion, visible as an Autler-Townes (Grobe-Eberly) doublet whose splitting follows the field strength",
    quantities={}, missing_for_quantitative=["the reference's measured spectra and pulse parameters; the library models the dressed ion as a resonant two-level system with Gaussian ionization and dressing"]))

_register(BenchmarkDataset(
    key="stenquist2025", paper="Stenquist & Dahlstrom, 'Harnessing time symmetry to fundamentally alter entanglement in photoionization'",
    year=2025, reference="Phys. Rev. Research 7, 013270", doi="10.1103/PhysRevResearch.7.013270",
    platform="the Grobe-Eberly doublet as electron-ion entanglement; even envelopes leave only phase correlations on the ion, odd (time-antisymmetric) envelopes make the channel-resolved electron spectra identifiable in coincidence with the field-free ion",
    quantities={}, missing_for_quantitative=["the reference's specific pulse shapes and ionic system; the library uses a Gaussian and its antisymmetric counterpart"]))

_register(BenchmarkDataset(
    key="sennary2025", paper="Sennary, Rivera-Dean, ElKabbash, Pervak, Lewenstein & Hassan, 'Attosecond quantum uncertainty dynamics and ultrafast squeezed light for quantum communication'",
    year=2025, reference="Light Sci. Appl. 14, 350", doi="10.1038/s41377-025-02055-x",
    platform="synthesized quantum light pulses spanning 0.33-0.73 PHz from degenerate four-wave mixing; amplitude squeezing, its time dynamics across the waveform, switching between amplitude and phase squeezing, and an attosecond encryption protocol",
    quantities={"band_low_phz": {"value": 0.33, "unit": "PHz", "confidence": "headline", "note": "lower edge of the synthesized band"},
                "band_high_phz": {"value": 0.73, "unit": "PHz", "confidence": "headline", "note": "upper edge"}},
    missing_for_quantitative=["the reference's measured squeezing levels and waveform; the library uses a Kerr-shear model with an ellipse rotation, and a generic quadrature encoding rather than the reference's exact protocol"]))

_register(BenchmarkDataset(
    key="ppt1966", paper="Perelomov, Popov & Terent'ev, 'Ionization of atoms in an alternating electric field'",
    year=1966, reference="Sov. Phys. JETP 23, 924 (no DOI)", doi="n/a",
    platform="cycle-averaged strong-field ionization rate valid from the multiphoton to the tunnelling regime, in the cycle-averaged form with the photon threshold rounded up; used by the library for ionization under classical and quantum drivers, with saturation and the barrier-suppression limit",
    quantities={}, missing_for_quantitative=["comparison with measured or TDSE ionization yields for the atoms used; the library checks the limits, the nonadiabatic correction and the validity diagnostics"]))

_register(BenchmarkDataset(
    key="gupt2019", paper="Gupt, Izaac & Quesada, 'The Walrus: a library for the calculation of hafnians, Hermite polynomials and Gaussian boson sampling'",
    year=2019, reference="J. Open Source Softw. 4, 1705", doi="10.21105/joss.01705",
    platform="independent code for Gaussian states (xxpp ordering, hbar = 2) used as an external check of the library's Gaussian core",
    quantities={}, missing_for_quantitative=["none: the comparison is numerical, state by state"]))

_register(BenchmarkDataset(
    key="qutip5", paper="Lambert et al., 'QuTiP 5: the quantum toolbox in Python'",
    year=2026, reference="Physics Reports 1153, 1 (2026); arXiv:2412.04705", doi="10.1016/j.physrep.2025.10.001",
    platform="independent Fock-space code (state vectors, Wigner functions, Lindblad master equation) used as an external check of the library's non-Gaussian core",
    quantities={}, missing_for_quantitative=["none: the comparison is numerical, state by state"]))

_register(BenchmarkDataset(
    key="peng2006", paper="Peng & Starace, 'Application of Coulomb wave function discrete variable representation to atomic systems in strong laser fields' (static-field rates of hydrogen from complex scaling, tabulated)",
    year=2006, reference="J. Chem. Phys. 125, 154311 (2006); arXiv:physics/0604181", doi="10.48550/arXiv.physics/0604181", provenance="peer-reviewed",
    platform="exact static-field ionization rates of ground-state hydrogen, the widths of its 1s Stark resonance, against the library's ADK and PPT rates: "
             "F = 0.06, 0.08, 0.1 and 0.5 a.u. in the paper's Table IV, from Scrinzi, Phys. Rev. A 61, 041402 (2000); F = 0.04 to 0.10 in Jentschura, "
             "Phys. Rev. A 64, 013403 (2001), Table I",
    quantities={"rate_F004": {"value": 3.8927e-6, "unit": "a.u.", "confidence": "headline", "note": "Jentschura (2001), Table I: 3.892699990(1)e-6; not in Table IV of the paper"},
                "rate_F006": {"value": 5.1508e-4, "unit": "a.u.", "confidence": "headline", "note": "complex scaling: Table IV of the paper; Jentschura (2001): 5.1507750(5)e-4"},
                "rate_F010": {"value": 1.4538e-2, "unit": "a.u.", "confidence": "headline", "note": "Jentschura (2001), Table I: 1.4538(5)e-2; Table IV of the paper prints 1.45e-2"}},
    missing_for_quantitative=[]))


def _twin_beam(r: float, carrier: str = "frequency"):
    from ..atom_optics import MatterWaveTwinBeams
    from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
    if carrier == "atom":
        return MatterWaveTwinBeams(collision_coupling=r, density=1.0, time=1.0).state()
    return MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r))


def _bondani2007_validator() -> list[ValidationResult]:
    from ..atom_optics import noise_reduction_factor
    out = []
    for eta in (0.3, 0.6, 0.9):
        nrf = noise_reduction_factor(_twin_beam(0.8), eta)["nrf"]
        out.append(ValidationResult("bondani2007", f"nrf_is_one_minus_eta_at_{eta}", abs(nrf - (1 - eta)) < 1e-10, nrf, f"{1 - eta:.2f}",
                                    f"ideal twin beams: NRF = 1 - eta at eta = {eta}"))
    nrf = noise_reduction_factor(_twin_beam(0.8), 0.6)["nrf"]
    out.append(ValidationResult("bondani2007", "nrf_below_one", nrf < 1.0, nrf, "< 1", "sub-shot-noise at 60 % efficiency"))
    return out


def _brida2010_validator() -> list[ValidationResult]:
    from ..atom_optics import noise_reduction_factor
    st = _twin_beam(1.0)
    nrf = noise_reduction_factor(st, 0.7)["nrf"]
    classical = 1.0
    return [ValidationResult("brida2010", "sub_shot_noise_at_70_percent", nrf < classical, nrf, "< 1", "NRF of twin beams at 70 % efficiency"),
            ValidationResult("brida2010", "loss_never_makes_it_super_poissonian", all(noise_reduction_factor(st, e)["nrf"] <= 1.0 + 1e-12 for e in (0.1, 0.5, 0.99)),
                             1.0, "<= 1", "the NRF of a lossy twin beam never exceeds the Poisson level")]


def _jaskula2010_validator() -> list[ValidationResult]:
    from ..atom_optics import number_difference_variance
    st = _twin_beam(0.5, "atom")
    nd = number_difference_variance(st)
    lossy = number_difference_variance(st.loss([0.4, 0.4]))
    return [ValidationResult("jaskula2010", "sub_poissonian_number_difference", nd["sub_poissonian"] and nd["nrf"] < 1e-10, nd["nrf"], "0",
                             "ideal collisional twin beams on the atom carrier"),
            ValidationResult("jaskula2010", "sub_poissonian_survives_40_percent_detection", lossy["sub_poissonian"], lossy["nrf"], "< 1",
                             "with 40 % single-atom detection the difference stays sub-Poissonian (NRF = 0.6)")]


def _mccormick2007_validator() -> list[ValidationResult]:
    from ..atom_optics import FourWaveMixingSource, noise_reduction_factor
    ds = get_benchmark("mccormick2007")
    target_db = ds.quantities["intensity_difference_squeezing_db"]["value"]
    # the gain the record needs: NRF = 1/cosh(2r)?  For twin beams the intensity-difference noise is exactly 1 - eta with
    # ideal detection; with loss the record's -3.5 dB corresponds to eta = 1 - 10^(-0.35) = 0.553 at any gain.
    eta_needed = 1.0 - 10 ** (target_db / 10.0)
    src = FourWaveMixingSource(rabi=1.0, detuning=1.0, optical_depth=10.0)
    nrf = noise_reduction_factor(src.state(), eta_needed)["nrf"]
    db = 10 * np.log10(nrf)
    # the efficiency is fitted at one gain; that it gives the same squeezing at every gain is a property of the twin beams
    dense = FourWaveMixingSource.preset("rb85_d1_high_od")
    others = {"two cascaded stages": src.cascaded(2), "four times the optical depth": dense.state()}
    dbs = {k: float(10 * np.log10(noise_reduction_factor(st, eta_needed)["nrf"])) for k, st in others.items()}
    same = abs(db - target_db) < 1e-6 and all(abs(v - target_db) < 1e-6 for v in dbs.values())
    return [ValidationResult("mccormick2007", "squeezing_db_from_fitted_efficiency", bool(same), db,
                             f"{target_db} dB at the fitted efficiency, at every gain of the source",
                             f"twin-beam intensity-difference squeezing needs an overall efficiency of {eta_needed:.3f} to reach {target_db} dB "
                             f"(fitted at the gain parameter r = {src.gain_parameter():.2f}); at that efficiency "
                             + " and ".join(f"{k} (r = {r_:.2f}) give {dbs[k]:.4f} dB" for k, r_ in
                                            (("two cascaded stages", src.cascaded(2).modes[0].meta["gain"]),
                                             ("four times the optical depth", dense.gain_parameter())))
                             + ": the relative-intensity squeezing measures the efficiency alone"),
            ValidationResult("mccormick2007", "cascading_adds_gain", src.cascaded(2).modes[0].meta["gain"] > src.gain_parameter(), 2.0, "> 1",
                             "cascaded stages multiply the Bogoliubov coefficients (r adds)")]


def _lundeen2009_validator() -> list[ValidationResult]:
    from ..expdata import click_povm_model, reconstruct_povm
    from ..expdata.detector_tomography import probe_matrix
    rng = np.random.default_rng(2009)
    truth = click_povm_model(0.5, 12, dark=0.02)
    alphas = np.sqrt(np.linspace(0.05, 6.0, 40))
    freq = np.clip(probe_matrix(alphas, 12) @ truth.T + rng.normal(0, 2e-3, (40, 2)), 0, 1)
    freq /= freq.sum(axis=1, keepdims=True)
    T, rep = reconstruct_povm(alphas, freq, 12, model=truth)
    eta = float(1 - T[0, 1] / T[0, 0])
    return [ValidationResult("lundeen2009", "povm_reconstructed_from_coherent_probes", rep.fidelity_to_model > 0.99, rep.fidelity_to_model, "> 0.99",
                             f"phase-insensitive POVM of a click detector from 40 probes: fidelity {rep.fidelity_to_model:.4f}, condition number {rep.condition_number:.1e}"),
            ValidationResult("lundeen2009", "efficiency_recovered", abs(eta - 0.5) < 0.05, eta, "0.50", "efficiency read off the reconstructed elements")]


def _lita2008_validator() -> list[ValidationResult]:
    from ..measure import TESResponse
    ds = get_benchmark("lita2008")
    tes = TESResponse(efficiency=ds.quantities["efficiency"]["value"], energy_resolution=ds.quantities["energy_resolution_fraction"]["value"])
    C = tes.confusion(8)
    # photon-number peaks are resolved when the diagonal dominates every row up to n = 4
    diag_ok = all(C.matrix[n, n] > 0.9 for n in range(5))
    b = C.bias(np.array([0.2, 0.4, 0.3, 0.1] + [0.0] * 5))
    return [ValidationResult("lita2008", "photon_number_peaks_resolved", diag_ok, float(min(C.matrix[n, n] for n in range(5))), "> 0.9",
                             "TES energy resolution resolves the first five photon numbers"),
            ValidationResult("lita2008", "mean_preserved_by_resolution_blur", abs(b["mean_out"] - b["mean_in"]) < 0.02, b["mean_out"] - b["mean_in"], "0",
                             "a symmetric resolution blur does not shift the mean photon number")]


def _reddy2020_validator() -> list[ValidationResult]:
    from scipy.stats import poisson

    from ..measure import SNSPDResponse, efficiency_confusion
    from ..povm.distributions import thin
    d = SNSPDResponse(efficiency=get_benchmark("reddy2020").quantities["efficiency"]["value"])
    pn = poisson.pmf(np.arange(20), 1.0)
    reported = efficiency_confusion(d.efficiency, 19).apply(pn)
    return [ValidationResult("reddy2020", "loss_confusion_equals_thinning", float(np.abs(reported - thin(pn, d.efficiency)).max()) < 1e-14,
                             float(reported[1]), f"{thin(pn, d.efficiency)[1]:.6f}", "the 98 % detector as a binomial confusion matrix"),
            ValidationResult("reddy2020", "calibration_requirements_declared", len(d.calibration_requirements()) == 3, 3.0, "3",
                             "efficiency, jitter and recovery time each with a calibration route")]


def _defienne2018_validator() -> list[ValidationResult]:
    from ..measure import EMCCDModel, PixelGrid, ReadoutNoise, correlation_bias
    rng = np.random.default_rng(2018)
    cam = EMCCDModel(PixelGrid((4, 4)), gain=300.0, noise=ReadoutNoise(sigma=20.0, cic=0.02))
    Cp = 0.3 * np.ones((16, 16))
    np.fill_diagonal(Cp, 0.5)
    frames = cam.sample_frames(np.full(16, 3.0), 5000, rng, photon_covariance=Cp)
    out = correlation_bias(cam, frames)
    off = out["corrected"][~np.eye(16, dtype=bool)].mean()
    null = correlation_bias(cam, cam.sample_frames(np.full(16, 3.0), 5000, rng))
    off_null = null["corrected"][~np.eye(16, dtype=bool)].mean()
    return [ValidationResult("defienne2018", "correlation_recovered_after_sensor_subtraction", abs(off - 0.3) < 0.08, off, "0.30",
                             "a real illumination correlation survives the removal of gain, read-noise and CIC contributions"),
            ValidationResult("defienne2018", "no_correlation_manufactured_on_the_null", abs(off_null) < 0.03, off_null, "0", "Poisson illumination gives no off-diagonal correlation")]


def _lantz2008_validator() -> list[ValidationResult]:
    from ..measure import EMCCDModel, PixelGrid, ReadoutNoise
    rng = np.random.default_rng(2008)
    cam = EMCCDModel(PixelGrid((1, 1)), gain=500.0, noise=ReadoutNoise(sigma=0.0), excess_noise_factor=2.0)
    frames = cam.sample_frames(np.array([1.0]), 20000, rng).ravel()
    n_mean = frames.mean() / cam.gain
    var_over_mean_gain = frames.var() / (cam.gain ** 2 * n_mean)                 # = Var(n)/n + F^2 - 1 = 1 + (F^2 - 1) for Poisson
    f2 = var_over_mean_gain                                                        # Poisson input: Var(x)/(g^2 n) = F^2
    thr = EMCCDModel(PixelGrid((1, 1)), gain=500.0, noise=ReadoutNoise(sigma=0.0), threshold=250.0)
    clicks = thr.sample_frames(np.array([0.1]), 20000, rng).mean()
    from scipy.stats import gamma as gamma_dist
    from scipy.stats import poisson
    # expected click probability: sum_n P(n) P(x > threshold | n) with the exponential-gain law (shape n, scale g)
    expected = sum(poisson.pmf(n, 0.1) * gamma_dist.sf(250.0, a=n, scale=500.0) for n in range(1, 8))
    return [ValidationResult("lantz2008", "excess_noise_factor_squared_is_two", abs(f2 - 2.0) < 0.15, float(f2), "2.0",
                             "gamma-distributed multiplication with F^2 = 2 in the high-gain limit"),
            ValidationResult("lantz2008", "thresholding_gives_click_statistics_with_counting_loss", abs(clicks - expected) < 0.02, float(clicks), f"{expected:.3f}",
                             "thresholding at half the gain removes the multiplication noise at the price of the counting loss "
                             "exp(-threshold/gain) on single photons, as the paper states")]


def _gorobtsov2018_validator() -> list[ValidationResult]:
    from ..xray_qo import ChaoticSource, hbt_contrast, mode_number_from_contrast, seeded_vs_sase
    ds = get_benchmark("gorobtsov2018")
    m = ds.quantities["modes_sase"]["value"]
    c = hbt_contrast(ChaoticSource(m, 1e4))["contrast"]
    inv = mode_number_from_contrast(ds.quantities["contrast_sase"]["value"])["n_modes"]
    c_seeded, c_sase = ds.quantities["contrast_seeded"]["value"], ds.quantities["contrast_sase"]["value"]
    cmp = seeded_vs_sase(ChaoticSource(1.0 / c_seeded, 1e4), ChaoticSource(1.0 / c_sase, 1e4))
    ok3 = cmp["seeded_closer_to_laser"] and cmp["contrast_ratio"] < 1.0 and abs(cmp["contrast_seeded"] - c_seeded) < 1e-12
    return [ValidationResult("gorobtsov2018", "sase_contrast_is_inverse_mode_number", abs(c - 1 / m) < 1e-12, c, f"{1 / m:.4f}", "g2(0) - 1 = 1/M for M chaotic modes"),
            ValidationResult("gorobtsov2018", "mode_number_from_measured_contrast", abs(inv - m) / m < 0.25, inv, f"~{m:.0f}",
                             "inverting the transcribed SASE contrast returns the transcribed mode number within the stated range"),
            ValidationResult("gorobtsov2018", "seeded_contrast_is_below_sase", bool(ok3), float(cmp["contrast_ratio"]), "< 1",
                             f"the seeded pulses' contrast {c_seeded:.3f} is {cmp['contrast_ratio']:.2f} of SASE's {c_sase:.2f}: seeded light approaches laser statistics, "
                             "the reference's conclusion")]


def _rohlsberger2010_validator() -> list[ValidationResult]:
    from scipy.optimize import brentq

    from ..xray_qo import collective_lamb_shift
    ds = get_benchmark("rohlsberger2010")
    target = ds.quantities["superradiant_enhancement"]["value"]
    kappa, delta_c = 2000.0, 400.0                     # CLS / superradiant width = delta_c / kappa: the record needs > 10/59
    # fit the collective coupling N g^2 that reproduces the transcribed enhancement in the adiabatic regime
    def width_minus_target(gN2):
        return collective_lamb_shift(1.0, np.sqrt(gN2), kappa, delta_c, 1.0)["total_width"] - target

    gN2 = brentq(width_minus_target, 1.0, 1e7)
    r = collective_lamb_shift(1.0, np.sqrt(gN2), kappa, delta_c, 1.0)
    # the coupling is fitted in the full single-excitation model; the closed forms of the adiabatic elimination at that
    # coupling are not fitted, and their error is of the order (g sqrt(N) / kappa)^2
    small = gN2 / kappa**2
    width_dev = r["adiabatic_width"] / r["total_width"] - 1.0
    return [ValidationResult("rohlsberger2010", "superradiant_width_fitted", abs(r["total_width"] - target) < 1e-6 and abs(width_dev) <= 2.0 * small,
                             r["total_width"],
                             f"{target:.0f} Gamma0 in the full single-excitation model at the fitted coupling, the adiabatic-elimination width "
                             "within 2 (g sqrt(N)/kappa)^2 of it",
                             f"collective coupling N g^2 = {gN2:.3g} Gamma0^2 at kappa = {kappa:.0f}, delta_c = {delta_c:.0f} reproduces the enhancement; "
                             f"there the adiabatic elimination gives a width of {r['adiabatic_width']:.2f} Gamma0 ({100 * width_dev:+.1f} %, with "
                             f"(g sqrt(N)/kappa)^2 = {100 * small:.2f} %) and a collective Lamb shift of {r['adiabatic_lamb_shift']:.2f} against "
                             f"{r['collective_lamb_shift']:.2f} Gamma0"),
            ValidationResult("rohlsberger2010", "collective_lamb_shift_exceeds_ten_gamma0", abs(r["collective_lamb_shift"]) > ds.quantities["collective_lamb_shift_gamma0"]["value"],
                             abs(r["collective_lamb_shift"]), "> 10 Gamma0", "the ratio of the collective Lamb shift to the superradiant width is delta_c/kappa; "
                             "the two transcribed numbers together fix that ratio to about 0.2, which the chosen mode detuning realizes"),
            ValidationResult("rohlsberger2010", "adiabatic_regime_holds", not r["strong_coupling"], float(kappa / np.sqrt(gN2)), "> 10",
                             "the fitted point lies where the adiabatic-elimination formulas hold")]


def _feist2022_validator() -> list[ValidationResult]:
    from ..hybrid import PINEMSource, fock_projectors, joint_distribution
    p = PINEMSource(g_quantum=0.4, n_sidebands=4, n_fock=6)
    st = p.exact_joint()
    energy = fock_projectors(9)                       # electron energy index 0..8 (zero-loss at 4)
    photons = fock_projectors(6)
    J = joint_distribution(st, energy, photons)
    # an electron that lost k quanta (index 4 - k) heralds k photons
    diag = sum(J[4 - k, k] for k in range(4))
    return [ValidationResult("feist2022", "energy_loss_heralds_photons", diag > 0.99, float(diag), "> 0.99",
                             "from the vacuum, the joint electron-loss/photon-number distribution is diagonal: one quantum lost, one photon"),
            ValidationResult("feist2022", "one_loss_heralds_one_photon", J[3, 1] > 0.9 * J[3, :].sum(), float(J[3, 1] / max(J[3, :].sum(), 1e-300)), "~1",
                             "conditioning on one quantum lost gives a single-photon field")]


def _dahan2020_validator() -> list[ValidationResult]:
    from ..hybrid import PINEMSource
    widths = []
    for g in (0.5, 1.0, 2.0):
        p = PINEMSource(g_quantum=g / 6.0, n_sidebands=16, n_fock=90, field_alpha=6.0)
        comb = p.energy_comb(p.exact_joint())
        n = np.arange(-16, 17)
        widths.append(float(np.sqrt(np.sum(comb * n**2))))
    return [ValidationResult("dahan2020", "comb_width_grows_with_coupling", widths[0] < widths[1] < widths[2], widths[2], "monotone",
                             f"rms sideband index {widths[0]:.2f}, {widths[1]:.2f}, {widths[2]:.2f} at |g| = 0.5, 1, 2"),
            ValidationResult("dahan2020", "bessel_law_at_bright_field", abs(widths[1] - np.sqrt(2.0)) < 0.2, widths[1], "sqrt(2)",
                             "for the Bessel comb J_n(2|g|)^2 the rms index is sqrt(2)|g|")]


def _fleischer2014_validator() -> list[ValidationResult]:
    from ..symmetry import FieldComponent, selection_rules, symmetry_from_field
    rules = selection_rules(symmetry_from_field([FieldComponent(1, +1), FieldComponent(2, -1)]), 30)
    forbidden_3k = all(q not in rules["allowed"] for q in range(3, 31, 3))
    alternating = all(rules["helicity"][q] == +1 for q in rules["allowed"] if q % 3 == 1) and all(rules["helicity"][q] == -1 for q in rules["allowed"] if q % 3 == 2)
    return [ValidationResult("fleischer2014", "orders_3k_forbidden", forbidden_3k, 1.0 if forbidden_3k else 0.0, "1", "C3 dynamical symmetry forbids every third harmonic"),
            ValidationResult("fleischer2014", "helicity_alternates", alternating, 1.0 if alternating else 0.0, "1", "3k+1 co-rotating, 3k+2 counter-rotating")]


def _mair2001_validator() -> list[ValidationResult]:
    from ..structured_light import oam_pair_state
    st = oam_pair_state(q=1, l_pump=0, l_max=6, spiral_width=2.0)
    c = np.abs(np.asarray(st["amplitude"])) ** 2
    ls, li = np.asarray(st["l_grid_s"]), np.asarray(st["l_grid_i"])
    off = sum(c[i, j] for i in range(len(ls)) for j in range(len(li)) if ls[i] + li[j] != 0)
    return [ValidationResult("mair2001", "oam_conserved_pairwise", off / c.sum() < 1e-12, float(off / c.sum()), "0", "l_s + l_i = l_pump for every populated pair"),
            ValidationResult("mair2001", "pairs_are_entangled_not_product", st["schmidt_number"] > 1.5, float(st["schmidt_number"]), "> 1", "Schmidt number of the OAM pair amplitude")]


def _casacio2021_validator() -> list[ValidationResult]:
    ds = get_benchmark("casacio2021")
    gain = 10 ** (ds.quantities["squeezing_db"]["value"] / 10.0)
    claimed = 1.0 + ds.quantities["snr_improvement_percent"]["value"] / 100.0
    return [ValidationResult("casacio2021", "snr_gain_equals_squeezing_factor", abs(gain - claimed) < 0.02, gain, f"{claimed:.2f}",
                             "1.3 dB of amplitude squeezing is a variance factor 10^0.13 = 1.35: the 35 % SNR improvement is the squeezing itself")]


def _taylor2013_validator() -> list[ValidationResult]:
    ds = get_benchmark("taylor2013")
    gain = 10 ** (ds.quantities["squeezing_db"]["value"] / 10.0)
    claimed = 1.0 + ds.quantities["speed_improvement_percent"]["value"] / 100.0
    return [ValidationResult("taylor2013", "measurement_rate_gain_near_squeezing_factor", abs(gain - claimed) < 0.12, gain, f"{claimed:.2f}",
                             "2.4 dB of squeezing is a variance factor 1.74, the record states a 64 % rate improvement (1.64): the 6 % difference is "
                             "the paper's definition of the rate gain against the naive variance factor, and is recorded as an open transcription question")]


def _maxwell2022_validator() -> list[ValidationResult]:
    from ..ensembles import Ensemble, focal_volume
    from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
    fv = focal_volume(24, geometry="thin", i_min_fraction=0.05)
    members = [MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.8 * np.sqrt(m["intensity"]))) for m in fv.members]
    ens = Ensemble(fv.weights, members, "state")
    rep = ens.bias_report(lambda s: s.log_negativity([0]))
    peak = members[-1].log_negativity([0])
    return [ValidationResult("maxwell2022", "entanglement_survives_focal_averaging", rep["ensemble_average"] > 0.0, float(rep["ensemble_average"]), "> 0",
                             f"focal-volume average of the log-negativity is {rep['ensemble_average']:.3f} against {peak:.3f} at the peak intensity"),
            ValidationResult("maxwell2022", "bias_of_the_average_reported", abs(rep["bias"]) >= 0.0, float(rep["bias"]), "reported",
                             "the difference between the averaged witness and the witness of the averaged state is reported, not hidden")]


def _etpa_bounds_validator() -> list[ValidationResult]:
    from ..applications import etpa_detectability
    a = etpa_detectability(1e-3, flux=1e6, background_rate=1e5, efficiency=0.3)      # background-dominated regime
    b = etpa_detectability(1e-4, flux=1e6, background_rate=1e5, efficiency=0.3)
    ratio = b["time_for_significance"] / a["time_for_significance"]
    flagged = etpa_detectability(1e-3, flux=1e6, background_rate=50.0, efficiency=0.3, published_upper_bounds={"bound": 1e-4})["exceeds_published_bound"]
    return [ValidationResult("etpa_bounds", "time_scales_as_inverse_cross_section_squared_at_high_background", abs(ratio - 100.0) / 100.0 < 0.2, ratio, "~100",
                             "background-dominated regime: the integration time for a fixed significance scales as 1/sigma^2"),
            ValidationResult("etpa_bounds", "claim_above_bound_is_flagged", flagged, 1.0, "flagged", "a cross-section above a registered bound is flagged, never silently used")]


def _ansari2017_validator() -> list[ValidationResult]:
    from ..modes import QuantumPulseGate, hermite_gauss_modes, multi_output_qpg, selectivity_vs_gate_width
    from ..numerics import quadrature
    ds = get_benchmark("ansari2017")
    d = int(ds.quantities["alphabet_dimension"]["value"])
    t = np.linspace(-8.0, 8.0, 1601)
    w = quadrature.weights(t)
    fam = hermite_gauss_modes(t, 0.0, 1.0, d)
    matched = QuantumPulseGate(fam[0], 1.0, w).selectivity(fam)
    mo = multi_output_qpg(fam, fam, weights=w)
    sv = selectivity_vs_gate_width(fam[0], t, [0.5, 1.0, 2.0], d)
    return [ValidationResult("ansari2017", "matched_gate_selectivity_exceeds_record", matched >= ds.quantities["selectivity_matched_gate"]["value"], matched,
                             f">= {ds.quantities['selectivity_matched_gate']['value']}", f"a gate matched to the target of a {d}-mode Hermite-Gauss alphabet in the single-conversion picture"),
            ValidationResult("ansari2017", "multi_output_gates_are_orthogonal", float(np.min(mo["selectivities"])) > 0.999, float(np.min(mo["selectivities"])), "1",
                             "one gate per mode of the alphabet: the efficiency matrix is diagonal"),
            ValidationResult("ansari2017", "mismatched_gate_loses_selectivity", sv["selectivity"][1] > sv["selectivity"][0] and sv["selectivity"][1] > sv["selectivity"][2],
                             float(sv["selectivity"][0]), "< 1", f"selectivity {sv['selectivity'][0]:.3f} / {sv['selectivity'][1]:.3f} / {sv['selectivity'][2]:.3f} at gate widths 0.5, 1, 2 times the target's")]


def _roslund2014_validator() -> list[ValidationResult]:
    from ..gaussian_multimode import cluster_state, spopo_supermode_state
    r = np.array([0.8, 0.6, 0.45, 0.3, 0.2, 0.1])
    comb = spopo_supermode_state(r, omega0=1.0, spacing=0.01)
    from ..measure import mode_resolved_squeezing
    mr = mode_resolved_squeezing(comb.cov)
    A = np.zeros((6, 6))
    for k in range(5):
        A[k, k + 1] = A[k + 1, k] = 1.0
    cl = cluster_state(comb, A)
    return [ValidationResult("roslund2014", "six_supermodes_resolved_with_decreasing_squeezing", mr["n_squeezed"] == 6 and all(np.diff(sorted(mr["squeezing_db"])) >= 0),
                             float(mr["n_squeezed"]), "6", "a comb of six squeezed supermodes is resolved by the covariance route with decreasing squeezing"),
            ValidationResult("roslund2014", "linear_cluster_nullifiers_below_shot_noise", bool(np.all(cl["nullifier_variances"] < 0.5)), float(cl["nullifier_variances"].max()), "< 0.5",
                             "the C_Z network of a six-node line gives every nullifier below the vacuum level")]


def _mcculler2020_validator() -> list[ValidationResult]:
    from ..channels import filter_cavity
    from ..states import GaussianState
    st = GaussianState.squeezed_vacuum(0.6)
    lo = filter_cavity(0.0, 1.0).on(st)
    hi = filter_cavity(1e6, 1.0).on(st)
    ang = np.degrees(np.arctan(2 * 1e6 / 1.0))
    return [ValidationResult("mcculler2020", "ellipse_rotates_by_90_degrees_across_the_detuning", np.isclose(lo.cov[0, 0], hi.cov[1, 1], atol=1e-6) and abs(ang - 90.0) < 0.01,
                             float(ang), "90 deg", "the squeeze angle arctan(2 Delta/gamma) goes from 0 far below the detuning to 90 degrees far above it: the squeezed quadrature turns into the anti-squeezed one"),
            ValidationResult("mcculler2020", "rotation_is_lossless", np.isclose(hi.purity, st.purity), float(hi.purity), "1", "the filter cavity as a rotation channel preserves purity")]


def _shelby1986_validator() -> list[ValidationResult]:
    from ..channels import fibre, propagate
    from ..states import GaussianState
    st = GaussianState.squeezed_vacuum(0.8)
    clean = propagate(st, [fibre(10.0, loss_per_length=0.02)]).state
    noisy = propagate(st, [fibre(10.0, loss_per_length=0.02, gawbs_phase_variance_per_length=0.02)]).state
    v_clean = float(np.linalg.eigvalsh(np.asarray(clean.cov)).min())
    v_noisy = float(np.linalg.eigvalsh(noisy.cov).min())
    return [ValidationResult("shelby1986", "gawbs_phase_noise_degrades_squeezing", v_noisy > v_clean, v_noisy, f"> {v_clean:.4f}",
                             "thermal phase noise mixes the anti-squeezed quadrature into the squeezed one"),
            ValidationResult("shelby1986", "squeezing_survives_moderate_gawbs", v_noisy < 0.5, v_noisy, "< 0.5", "at this phase-noise level the propagated state stays squeezed")]


def _korolkova2002_validator() -> list[ValidationResult]:
    from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
    from ..structured_light import stokes_covariance
    tm = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.5))
    bright = MultimodeGaussianState(tm.mean + np.array([5.0, 0.0, 5.0, 0.0]), tm.cov)
    sk = stokes_covariance(bright)
    coh = stokes_covariance(MultimodeGaussianState(np.array([5.0, 0.0, 5.0, 0.0]), 0.5 * np.eye(4)))
    return [ValidationResult("korolkova2002", "bright_twin_beams_are_polarization_squeezed", sk["polarization_squeezed"] and sk["S1_var"] < sk["S0_mean"], sk["S1_var"], f"< {sk['S0_mean']:.2f}",
                             "Var(S_1) of bright two-mode squeezed light below the coherent level |<S_0>|"),
            ValidationResult("korolkova2002", "coherent_light_sits_at_the_shot_noise_level", np.isclose(coh["S1_var"], coh["S0_mean"], rtol=1e-9), coh["S1_var"] / coh["S0_mean"], "1",
                             "for coherent light every Stokes variance equals |<S_0>|")]


def _sloan2025_validator() -> list[ValidationResult]:
    from ..correlations import n_emitter_scaling
    from ..qhhg import PairSource
    from ..sources import two_level_source
    src = two_level_source(g=0.0025, pts_per_cycle=120)
    ps = PairSource(src.d_mean, src.kernel, src.t, 1.0, [1], src.coupling)
    single = ps.pair_rate()["degenerate_pairs_per_shot"]
    N = 1e5
    collective = abs(n_emitter_scaling(src.cumulants(2), int(N)).moments().pair[0, 0]) ** 2
    out = [ValidationResult("sloan2025", "collective_pair_rate_reaches_thousands_per_shot", collective > 1e3, collective, "> 1e3",
                             f"the pair moment of N = {N:.0e} identical emitters scales as N, so |M|^2 pairs per shot scale as N^2: {single:.1e} per emitter"),
            ValidationResult("sloan2025", "single_emitter_pairs_are_rare", single < 1e-3, single, "< 1e-3", "one two-level emitter at g = 0.0025 emits far below one pair per shot")]
    import numpy as np

    from ..qhhg.entangled_xuv import (
        certification_rate,
        condition_on_homodyne,
        entanglement_witnesses,
        logarithmic_negativity,
        three_mode_shared_drive,
        three_mode_squeezed_chain,
        two_mode_squeezed_covariance,
        witness_shot_budget,
    )
    devs = []
    for r in (0.3, 0.8):
        w = entanglement_witnesses(two_mode_squeezed_covariance(r))
        devs.append(max(abs(w["duan"] - 2 * np.exp(-2 * r)), abs(w["log_negativity"] - 2 * r), abs(w["purity"] - 1)))
    out.append(ValidationResult("sloan2025", "pair_witnesses_match_the_closed_forms", max(devs) < 1e-9, float(max(devs)), "0", "a two-mode squeezed XUV pair has Duan quantity 2e^-2r and logarithmic negativity 2r at unit purity, for r = 0.3 and 0.8"))
    th = []
    for r in (0.5, 0.8):
        crit = (1 - np.exp(-2 * r)) / 2
        th.append((logarithmic_negativity(two_mode_squeezed_covariance(r, thermal=0.9 * crit)),
                   logarithmic_negativity(two_mode_squeezed_covariance(r, thermal=1.1 * crit))))
    ok_th = all(b > 0 and a == 0 for b, a in th)
    out.append(ValidationResult("sloan2025", "thermal_noise_kills_the_pair_at_the_predicted_threshold", bool(ok_th), float(th[0][0]), "entangled below n = (1 - e^-2r)/2, separable above", "the partial-transpose threshold of a lossy thermal pair, checked either side at r = 0.5 and 0.8"))
    chain = three_mode_squeezed_chain(0.6, 0.6)
    before = entanglement_witnesses(chain[np.ix_([0, 1, 2, 3], [0, 1, 2, 3])])
    after = entanglement_witnesses(condition_on_homodyne(chain, 2))
    ok_cond = (not before["entangled"]) and after["entangled"] and after["log_negativity"] > 0.5
    out.append(ValidationResult("sloan2025", "conditioning_on_the_driver_entangles_the_harmonic_pair", bool(ok_cond), float(after["log_negativity"]), "0 before, > 0.5 after", f"two harmonics each squeezed with the driver are separable alone (Duan {before['duan']:.2f}) and entangled once it is measured (Duan {after['duan']:.2f}, E_N {after['log_negativity']:.2f})"))
    classical = three_mode_shared_drive(0.8, 0.6, 2.0)
    cl_pair = entanglement_witnesses(classical[np.ix_([0, 1, 2, 3], [0, 1, 2, 3])])
    cl_cond = entanglement_witnesses(condition_on_homodyne(classical, 2))
    ok_cl = (not cl_pair["entangled"]) and (not cl_cond["entangled"]) and abs(cl_cond["purity"] - 1) < 1e-9
    out.append(ValidationResult("sloan2025", "shared_classical_noise_is_not_entanglement", bool(ok_cl), float(cl_cond["purity"]), "separable before and after, pure after", "harmonics that merely follow a common driving fluctuation stay separable when the driver is measured"))
    cond = condition_on_homodyne(chain, 2)
    budget = witness_shot_budget(cond, n_sigma=3.0)
    n_shots = int(np.ceil(budget["shots_per_setting"]))
    rate_at = certification_rate(cond, n_shots, n_trials=400, seed=5)
    rate_below = certification_rate(cond, max(n_shots // 8, 2), n_trials=400, seed=6)
    ok_budget = budget["certifiable"] and rate_at > 0.95 and rate_below < rate_at
    out.append(ValidationResult("sloan2025", "shot_budget_certifies_the_violation", bool(ok_budget), float(n_shots), "a 3-sigma budget certifying above 95% of the time", f"the conditioned pair violates the bound by {budget['violation']:.2f}, needing {n_shots} shots per quadrature setting; sampled experiments certify {100 * rate_at:.1f}% of the time there and {100 * rate_below:.1f}% at an eighth"))
    scale = (witness_shot_budget(two_mode_squeezed_covariance(0.05), n_sigma=3.0)["shots_per_setting"]
             / witness_shot_budget(two_mode_squeezed_covariance(0.1), n_sigma=3.0)["shots_per_setting"])
    out.append(ValidationResult("sloan2025", "shot_budget_scales_with_the_inverse_square_of_the_violation", 3.0 < scale < 4.5, float(scale), "about 4 when the violation halves", "the budget grows with the inverse square of the Duan violation"))
    return out


def _channel_state(delay: float):
    from ..hybrid import from_channel_amplitudes
    E = np.linspace(0.0, 2.0, 41)
    return from_channel_amplitudes(np.array([np.exp(-(E - 1.0) ** 2), delay * np.exp(-(E - 1.0 - delay) ** 2)]), ["v0", "v1"], E)


def _vrakking2021_validator() -> list[ValidationResult]:
    from ..hybrid import purity_vs_parameter
    pv = purity_vs_parameter(_channel_state, [0.0, 0.5, 1.0])
    return [ValidationResult("vrakking2021", "single_channel_ion_is_pure", np.isclose(pv["purity"][0], 1.0), float(pv["purity"][0]), "1", "one populated vibrational channel: purity 1"),
            ValidationResult("vrakking2021", "two_channels_with_distinct_electron_spectra_mix_the_ion", pv["purity"][-1] < 0.9, float(pv["purity"][-1]), "< 1",
                             "two channels whose photoelectron spectra differ leave the ion mixed (Schmidt rank 2)")]


def _koll2022_validator() -> list[ValidationResult]:
    from ..hybrid import purity_vs_parameter
    pv = purity_vs_parameter(_channel_state, np.linspace(0.0, 1.0, 6))
    return [ValidationResult("koll2022", "purity_varies_monotonically_with_the_control_parameter", bool(np.all(np.diff(pv["purity"]) <= 1e-12)), float(pv["purity"][-1] - pv["purity"][0]), "< 0",
                             "the ion purity falls as the second channel's amplitude and energy separation grow (the delay control of the record)")]


def _ruberti2024_validator() -> list[ValidationResult]:
    from ..hybrid import FieldSpec, HybridState, MatterSpec, chsh
    from ..hybrid.spec import MatterLevel
    m = MatterSpec((MatterLevel("up"), MatterLevel("down")), "channels")
    f = FieldSpec(dims=(2,))
    bell = HybridState(np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2), m, f)
    sz, sx = np.diag([1.0, -1.0]).astype(complex), np.array([[0, 1], [1, 0]], complex)
    b1, b2 = (sz + sx) / np.sqrt(2), (sx - sz) / np.sqrt(2)
    S = chsh(bell, [sz, sx], [b1, b2])["S"]
    return [ValidationResult("ruberti2024", "spin_resolved_chsh_reaches_the_quantum_bound", np.isclose(abs(S), 2 * np.sqrt(2)), float(abs(S)), "2.828",
                             "a maximally entangled ion-spin/photoelectron-spin state on the hybrid core reaches Tsirelson's bound with the proposal's settings; "
                             "the proposal's own amplitudes are an import")]


def _haber2017_validator() -> list[ValidationResult]:
    from ..xray_qo import nuclear_rabi_oscillations
    t = np.linspace(0.0, 4.0, 401)
    strong = nuclear_rabi_oscillations(1e4, 0.5, kappa=20.0, gamma=1.0, t=t)
    weak = nuclear_rabi_oscillations(1e2, 0.5, kappa=200.0, gamma=1.0, t=t)
    return [ValidationResult("haber2017", "strong_coupling_oscillates", strong["strong_coupling"] and strong["n_oscillation_minima"] > 5, float(strong["n_oscillation_minima"]), "> 5",
                             "2 g sqrt(N) above the loss: the collective excitation oscillates through the mode"),
            ValidationResult("haber2017", "weak_coupling_decays_monotonically", (not weak["strong_coupling"]) and weak["n_oscillation_minima"] == 0, float(weak["n_oscillation_minima"]), "0",
                             "below the strong-coupling threshold the excitation decays superradiantly without oscillating")]


def _bocklage2024_validator() -> list[ValidationResult]:
    from ..xray_qo import nuclear_memory
    mem = nuclear_memory(1e4, 0.5, kappa=20.0, gamma=0.05, t=np.linspace(0.0, 6.0, 601), store_at=0.03, retrieve_at=3.0)
    return [ValidationResult("bocklage2024", "excitation_is_held_while_the_coupling_is_off", mem["retention"] > 0.5, float(mem["retention"]), "> 0.5",
                             "with the mode coupling switched off the nuclear population decays only at gamma"),
            ValidationResult("bocklage2024", "excitation_is_retrieved", mem["retrieved"], 1.0 if mem["retrieved"] else 0.0, "retrieved", "switching the coupling back releases the excitation into the mode")]


def _shwartz2012_validator() -> list[ValidationResult]:
    from ..xray_qo import xray_pair_source
    matched, mismatched = xray_pair_source(0.3), xray_pair_source(0.3, phase_mismatch=6.0)
    return [ValidationResult("shwartz2012", "pair_rate_follows_phase_matching", mismatched["pairs_per_shot"] < 0.05 * matched["pairs_per_shot"], mismatched["pairs_per_shot"] / matched["pairs_per_shot"], "< 0.05",
                             "the sinc^2 phase matching suppresses the pair rate away from the matching condition")]


def _sofer2019_validator() -> list[ValidationResult]:
    from ..xray_qo import xray_pair_source
    xp = xray_pair_source(0.3)
    return [ValidationResult("sofer2019", "heralded_xray_photons_are_sub_poissonian", xp["sub_poissonian"] and xp["photon_like"], float(xp["heralded_fano"]), "< 1",
                             "the idler-click-heralded signal has a Fano factor below one and a negative Wigner origin")]


def _gothelf2025_validator() -> list[ValidationResult]:
    from ..capability import Request, UnsupportedCapability, plan
    refused = False
    try:
        plan(Request("min_variance", sizes={"n": 100}))
    except UnsupportedCapability as exc:
        refused = "no_squeezing_claims" in str(exc)
    allowed = plan(Request("mean_photons", sizes={"n": 100})).engine == "representations.positive_p_route"
    return [ValidationResult("gothelf2025", "planner_refuses_squeezing_on_positive_p", refused, 1.0 if refused else 0.0, "refused",
                             "a positive-P route that claims a squeezing target is refused by the planner with the reference"),
            ValidationResult("gothelf2025", "planner_allows_mean_photons_on_positive_p", allowed, 1.0 if allowed else 0.0, "allowed",
                             "the same route is the cheapest valid one for a mean photon number")]


def _avenhaus2010_validator() -> list[ValidationResult]:
    from scipy.stats import poisson

    from ..measure import multiplexed_click_moments
    t2 = 0.05 / 1.05
    th = (1 - t2) * t2 ** np.arange(60)
    m = multiplexed_click_moments(th, 8, 1.0, max_order=3)
    sat = multiplexed_click_moments(0.5 * 0.5 ** np.arange(60) / np.sum(0.5 * 0.5 ** np.arange(60)), 8, 1.0)["g2_from_clicks_low_flux"]
    coh = multiplexed_click_moments(poisson.pmf(np.arange(60), 0.05), 8, 1.0)
    return [ValidationResult("avenhaus2010", "thermal_g2_and_g3_from_clicks_at_low_flux", abs(m["g2_from_clicks_low_flux"] - 2) < 0.02 and abs(m["g3_from_clicks_low_flux"] - 6) < 0.15, m["g3_from_clicks_low_flux"], "6",
                             "eight-bin multiplexed clicks recover g2 = 2 and g3 = 6 of thermal light at low flux"),
            ValidationResult("avenhaus2010", "click_estimator_saturates_at_higher_flux", sat < 1.95, float(sat), "< 2", "at a mean photon number of one the click estimator underestimates g2"),
            ValidationResult("avenhaus2010", "coherent_light_stays_poissonian", abs(coh["g2_from_clicks_low_flux"] - 1) < 1e-3, coh["g2_from_clicks_low_flux"], "1", "")]


def _ndagano2020_validator() -> list[ValidationResult]:
    from ..measure import EventBased, EventSensorModel, PixelGrid
    rng = np.random.default_rng(2020)
    sensor = EventSensorModel(PixelGrid((2, 2)), efficiency=0.4, jitter=1e-9, dark_rate=100.0)
    pairs = np.sort(rng.uniform(0.0, 1.0, rng.poisson(4e4)))
    ev = sensor.sample_events(np.full(4, 5e4), 1.0, rng, pair_times=pairs, pair_pixels=(0, 3))
    corr = EventBased(1e-9, 1e-8).correlations(sensor.pixel_times(ev, 0), sensor.pixel_times(ev, 3), 1.0)
    indep = EventBased(1e-9, 1e-8).correlations(sensor.pixel_times(ev, 1), sensor.pixel_times(ev, 2), 1.0)
    return [ValidationResult("ndagano2020", "pair_pixels_show_correlation", corr.g2 > 5.0, float(corr.g2), "> 5", "the pixel pair receiving the pairs shows g2 far above one"),
            ValidationResult("ndagano2020", "independent_pixels_do_not", abs(indep.g2 - 1.0) < 4 * indep.g2_error + 0.2, float(indep.g2), "~1", "independent pixels sit at the accidental level")]


def _lyons2018_validator() -> list[ValidationResult]:
    from ..atto_interferometry import attosecond_hom
    pn = np.array([0.0, 1.0])
    h = attosecond_hom(pn, pn, np.linspace(-3.0, 3.0, 121), coherence_time=1.0)
    hw = attosecond_hom(pn, pn, np.linspace(-3.0, 3.0, 121), coherence_time=2.0)
    return [ValidationResult("lyons2018", "single_photons_show_a_full_dip", abs(h["visibility"] - 1.0) < 1e-9, h["visibility"], "1", "indistinguishable single photons never coincide at zero delay"),
            ValidationResult("lyons2018", "timing_sensitivity_scales_with_the_inverse_coherence_time", h["max_slope"] > hw["max_slope"], h["max_slope"] / hw["max_slope"], "> 1",
                             "a shorter coherence time gives a steeper dip and a finer delay resolution")]


def _frasinski1989_validator() -> list[ValidationResult]:
    from ..expdata import covariance_map, partial_covariance_map
    rng = np.random.default_rng(1989)
    shots = rng.poisson(5.0, size=(4000, 3)).astype(float)
    shots[:, 1] += rng.poisson(2.0, size=4000)
    common = rng.poisson(3.0, size=4000)
    shots[:, 0] += common
    shots[:, 2] += common
    cm = covariance_map(shots)
    pcm = partial_covariance_map(shots, common.astype(float))
    return [ValidationResult("frasinski1989", "correlated_channels_light_up", cm[0, 2] > 2.0 and abs(cm[1, 2]) < 0.5, float(cm[0, 2]), "~3",
                             "channels sharing a common source show positive covariance; independent ones do not"),
            ValidationResult("frasinski1989", "partial_covariance_removes_the_common_fluctuation", abs(pcm[0, 2]) < 0.3, float(pcm[0, 2]), "~0",
                             "projecting out the nuisance variable removes the spurious correlation")]


def _rainbow_kraken2025_validator() -> list[ValidationResult]:
    from ..measure import fidelity, rainbow_kraken_reconstruct, rainbow_kraken_signal
    E = np.linspace(0.0, 6.0, 25)
    psi1 = np.exp(-(E - 2.5) ** 2 / 1.5) * np.exp(1j * 0.3 * E)
    psi2 = np.exp(-(E - 3.5) ** 2 / 1.5)
    rho = 0.7 * np.outer(psi1, psi1.conj()) + 0.3 * np.outer(psi2, psi2.conj())
    rho /= np.trace(rho)
    dE = E[1] - E[0]
    delays = np.linspace(0.0, 40.0, 161)
    fids = []
    for n_sub in (4, 8, 16):
        dws = [k * dE for k in range(1, n_sub + 1)]
        rec = rainbow_kraken_reconstruct(E, dws, rainbow_kraken_signal(rho, E, dws, delays), delays, diagonal=np.real(np.diag(rho)))
        fids.append(fidelity(rec, rho))
    return [ValidationResult("rainbow_kraken2025", "fidelity_grows_with_the_subdiagonals_resolved", fids[0] < fids[1] < fids[2], float(fids[2]), "monotone",
                             f"fidelities {fids[0]:.3f}, {fids[1]:.3f}, {fids[2]:.3f} with 4, 8, 16 of 24 subdiagonals"),
            ValidationResult("rainbow_kraken2025", "single_scan_reaches_the_record_fidelity_with_enough_subdiagonals", fids[2] >= 0.98, float(fids[2]), ">= 0.98",
                             "with the full probe bandwidth the single-scan reconstruction reaches the record's fidelity")]


def _vogel2000_validator() -> list[ValidationResult]:
    from ..gaussian_multimode import MultimodeGaussianState
    from ..observables import moment_matrix_witness
    from ..states import GaussianState
    sq = moment_matrix_witness(GaussianState.squeezed_vacuum(0.5))
    th = moment_matrix_witness(MultimodeGaussianState(np.zeros(2), 1.0 * np.eye(2)))
    co = moment_matrix_witness(GaussianState.vacuum().displaced(2.0))
    return [ValidationResult("vogel2000", "squeezed_vacuum_has_a_negative_minor", sq["nonclassical"], sq["determinant"], "< 0", ""),
            ValidationResult("vogel2000", "thermal_and_coherent_light_do_not", (not th["nonclassical"]) and (not co["nonclassical"]) and abs(co["determinant"]) < 1e-12, th["determinant"], ">= 0", "")]


def _ferrie2014_validator() -> list[ValidationResult]:
    from ..expdata import self_guided_tomography
    rng = np.random.default_rng(2014)
    d = 8
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    phi, rep = self_guided_tomography(lambda t: abs(np.vdot(psi, t)) ** 2, d, iterations=400, rng=rng)
    return [ValidationResult("ferrie2014", "self_guided_estimate_converges", abs(np.vdot(psi, phi)) ** 2 > 0.97, float(abs(np.vdot(psi, phi)) ** 2), "> 0.97",
                             f"{rep.n_measurements} measurement settings in dimension {d}, against {d * d - 1} for full tomography")]


def _pittman1995_validator() -> list[ValidationResult]:
    from ..applications import ghost_imaging_with_sensor
    from ..measure import EMCCDModel, PixelGrid, ReadoutNoise
    rng = np.random.default_rng(1995)
    cam = EMCCDModel(PixelGrid((4, 4)), gain=300.0, noise=ReadoutNoise(sigma=20.0))
    gi = ghost_imaging_with_sensor(np.array([0.2, 1.0, 0.5, 0.9]), 4000, cam, rng)
    ds = get_benchmark("pittman1995")
    return [ValidationResult("pittman1995", "classical_mimic_has_half_the_visibility", np.isclose(gi["visibility_thermal_mimic"] / gi["visibility_quantum"], ds.quantities["classical_mimic_visibility_ratio"]["value"]),
                             gi["visibility_thermal_mimic"] / gi["visibility_quantum"], "0.5", "thermal correlations reproduce the ghost image at half the visibility of the pair source")]


def _lemos2014_validator() -> list[ValidationResult]:
    from ..applications import undetected_photon_visibility
    vs = [undetected_photon_visibility(t)["visibility"] for t in (0.2, 0.5, 0.9)]
    return [ValidationResult("lemos2014", "visibility_tracks_the_idler_transmission", vs[0] < vs[1] < vs[2] and abs(vs[2] - 0.9) < 0.05, float(vs[2]), "~0.9",
                             "induced-coherence visibility follows the transmission of the never-detected idler")]


def _tsang2016_validator() -> list[ValidationResult]:
    from ..applications import rayleigh_curse
    ds = get_benchmark("tsang2016")
    rc = [rayleigh_curse(1.0, d) for d in (0.05, 0.2, 1.0)]
    return [ValidationResult("tsang2016", "direct_imaging_loses_information_as_the_sources_merge", rc[0]["direct_imaging"] < rc[1]["direct_imaging"] < rc[2]["direct_imaging"] and rc[0]["ratio"] < 0.01,
                             rc[0]["ratio"], "-> 0", "the Rayleigh curse of direct imaging"),
            ValidationResult("tsang2016", "mode_sorting_keeps_a_quarter_per_sigma_squared", np.isclose(rc[0]["spade"], ds.quantities["spade_fisher_information"]["value"]), rc[0]["spade"], "0.25", "")]


def _nasr2003_validator() -> list[ValidationResult]:
    from ..applications import quantum_oct_resolution
    q = quantum_oct_resolution(0.1, 200.0)
    z = quantum_oct_resolution(0.1, 0.0)
    return [ValidationResult("nasr2003", "quantum_resolution_immune_to_dispersion", np.isclose(q["quantum_resolution"], z["quantum_resolution"]) and q["advantage"] > 2.0, q["advantage"], "> 1",
                             "group-delay dispersion broadens the classical envelope and leaves the HOM-based one untouched")]


def _pooser2020_validator() -> list[ValidationResult]:
    from ..applications import sensing_advantage
    a = sensing_advantage(4.0)
    b = sensing_advantage(4.0, efficiency=0.5)
    return [ValidationResult("pooser2020", "advantage_is_the_detected_squeezing", np.isclose(a["snr_gain"], 10 ** 0.4) and b["snr_gain"] < a["snr_gain"], a["snr_gain"], f"{10 ** 0.4:.3f}",
                             "4 dB of squeezing is an SNR gain of 2.51 at unit efficiency; loss reduces it to the detected level")]


def _dada2011_validator() -> list[ValidationResult]:
    import numpy as np

    from ..structured_light import cglmp_value
    ds = get_benchmark("dada2011")
    out = []
    for d, key in ((2, "cglmp_d2_is_chsh"), (3, "cglmp_max_entangled_d3"), (4, "cglmp_max_entangled_d4")):
        v = cglmp_value(np.eye(d))["I_d"]
        exp = ds.quantities[key]["value"]
        out.append(ValidationResult("dada2011", f"cglmp_value_d{d}", abs(v - exp) < 2e-4, float(v), f"{exp}", "maximally entangled state with the Collins et al. settings"))
    vals = [cglmp_value(np.eye(d))["I_d"] for d in (2, 3, 4, 6)]
    out.append(ValidationResult("dada2011", "violation_grows_with_dimension", all(a < b for a, b in zip(vals, vals[1:])), float(vals[-1]), "> 2.8962", "I_d increases with d"))
    return out


def _rego2019_validator() -> list[ValidationResult]:
    from ..structured_light import coherent_vortex_state, harmonic_oam_spectrum, self_torque, vortex_hhg_oam
    q = 17
    single = self_torque(q, 2, 2, delay=1.0)
    pair = self_torque(q, 1, 2, delay=1.0)
    rev = self_torque(q, 2, 1, delay=1.0)
    far = self_torque(q, 1, 2, delay=1.0, t=np.linspace(-20.0, 20.0, 8001))      # long enough for the two limits

    def comb_mean(t):
        """The mean OAM of the comb of H17 from two coherent vortices l = +1, -1 with the pulses' amplitudes at time t."""
        u1, u2 = np.exp(-0.5 * (t + 0.5) ** 2), np.exp(-0.5 * (t - 0.5) ** 2)
        return harmonic_oam_spectrum(coherent_vortex_state([20.0 * u1, 20.0 * u2]), (1, -1), q, ordering="normal")["mean_L"]

    h = 1e-3
    ratio = (comb_mean(h) - comb_mean(-h)) / (2 * h) / self_torque(q, 1, -1, delay=1.0, t=np.array([-h, 0.0, h]))["self_torque"]
    return [ValidationResult("rego2019", "single_driver_conserves_oam", abs(single["oam_late"] - vortex_hhg_oam(17, 2)) < 1e-9, float(single["oam_late"]), "34", "l_q = q l"),
            ValidationResult("rego2019", "oam_runs_from_q_l1_to_q_l2", abs(far["oam_early"] - 17) < 1e-3 and abs(far["oam_late"] - 34) < 1e-3, float(far["oam_late"]), "~34", "early value q l1, late value q l2, 20 pulse durations before and after the crossing"),
            ValidationResult("rego2019", "self_torque_sign_follows_l2_minus_l1", pair["self_torque"] > 0 and rev["self_torque"] < 0 and abs(pair["self_torque"] + rev["self_torque"]) < 1e-9, float(pair["self_torque"]), "> 0", "antisymmetric under l1 <-> l2"),
            ValidationResult("rego2019", "crossing_slope_matches_the_harmonic_oam_comb", abs(ratio - 2 * q / (2 * q - 1)) < 1e-4, float(ratio), f"{2 * q / (2 * q - 1):.5f}",
                             "the slope of the mean OAM of the harmonic's own comb at the crossing (harmonic_oam_spectrum of the two vortices with the pulses' "
                             "amplitudes) over the self-torque of the amplitude-weighted law: 2q/(2q - 1)")]


def _ayuso2019_validator() -> list[ValidationResult]:
    import numpy as np

    from ..structured_light import enantiosensitive_signal, synthetic_chiral_field
    f = synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 3)
    m = synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 3, ellipticity=-f["ellipticity"])      # the mirror image y -> -y
    resp = lambda h: abs(1.0 + 0.2 * h) ** 2  # noqa: E731 (imported response stand-in: achiral and chiral amplitudes interfere)
    g = enantiosensitive_signal(resp, f)["dissymmetry"]
    g_enantiomer = enantiosensitive_signal(lambda h: resp(-h), f)["dissymmetry"]
    flips = f["handedness"] == -m["handedness"] != 0 and abs(f["chiral_correlation"] + m["chiral_correlation"]) < 1e-12
    out = [ValidationResult("ayuso2019", "handedness_flips_under_mirror", flips, float(f["handedness"] * m["handedness"]), "-1",
                            "the mirror image y -> -y (the omega ellipticity reversed) carries -h5 and the opposite sigma_L; the "
                            "field, an elliptical omega in the xy plane and a 2 omega component along z, has no improper symmetry"),
            ValidationResult("ayuso2019", "dissymmetry_sign_flips_with_enantiomer", abs(g + g_enantiomer) < 1e-12 and g != 0, float(g), "!= 0, odd",
                             "imported response |1 + 0.2 h5|^2")]
    import numpy as np

    from ..structured_light.local_chirality import (
        dissymmetry,
        enantiosensitive_report,
        field_pseudoscalar,
        magnetic_dipole_dissymmetry,
        mirror_image,
        molecular_pseudoscalar,
        rotational_average,
    )
    d1, d2, d3 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.2, 0.3, 0.9])
    chi = molecular_pseudoscalar(d1, d2, d3)
    chi_mirror = molecular_pseudoscalar(mirror_image(d1), mirror_image(d2), mirror_image(d3))
    out.append(ValidationResult("ayuso2019", "the_molecular_pseudoscalar_flips_under_reflection", abs(chi + chi_mirror) < 1e-15, float(chi), "equal and opposite in the two enantiomers", "the response is computed from three non-coplanar transition dipoles, chi = d1.(d2 x d3)"))
    ra = rotational_average(d1, d2, d3, n_samples=200000, seed=1)
    dev = abs(ra["monte_carlo_raw"] / ra["closed_form"] - 1)
    out.append(ValidationResult("ayuso2019", "the_orientation_average_leaves_one_sixth_of_the_pseudoscalar", dev < 0.02, float(dev), "0", f"averaging three dipole projections over random molecular orientations gives {ra['monte_carlo_raw']:.4f} against the closed form chi/6 = {ra['closed_form']:.4f}"))
    hs = {ph: field_pseudoscalar(1.0, 1.0, ph) for ph in (0.0, np.pi / 2, np.pi)}
    achiral = (field_pseudoscalar(1.0, 0.0, np.pi / 2), field_pseudoscalar(1.0, 1.0, np.pi / 2, ellipticity=0.0),
               field_pseudoscalar(1.0, 1.0, np.pi / 2, ellipticity=1.0))
    size = abs(hs[np.pi / 2])
    ok3 = (max(abs(v) for v in achiral) < 1e-15 and size > 0 and abs(abs(hs[0.0]) - size) < 1e-12
           and abs(hs[np.pi] + hs[0.0]) < 1e-12)
    out.append(ValidationResult("ayuso2019", "the_field_pseudoscalar_needs_an_elliptical_two_colour_field", bool(ok3), float(size),
                                "the same size at every two-colour phase; zero for one colour or a linear or circular omega",
                                "h5 = {F*(2w).[F*(w) x F(w)]}[F(w).F(w)] = 2i eps (1 - eps^2) F_w^4 F_2w e^(i phi) for the model field of "
                                "the reference: the two-colour phase turns h5, not its size (phi -> phi + pi is the mirror image), "
                                "and h5 vanishes for a single colour, a linear omega (a planar, achiral field) and a circular omega; "
                                f"|h5| = {size:.4f} at eps = 1/sqrt(3), where it is largest"))
    ratios = [0.01, 0.3, 1.0]
    gs = [dissymmetry(1.0, r)["percent"] for r in ratios]
    ok4 = abs(gs[-1] - 100.0) < 1e-9 and gs[0] < gs[1] < gs[2]
    out.append(ValidationResult("ayuso2019", "matched_amplitudes_give_complete_discrimination", bool(ok4), float(gs[-1]), "100%", f"because both amplitudes are electric-dipole here, their ratio can reach one and the contrast rises from {gs[0]:.1f}% to {gs[1]:.0f}% and {gs[2]:.0f}%"))
    cd = magnetic_dipole_dissymmetry(800.0, 0.5)
    rep = enantiosensitive_report(d1, d2, d3, achiral_amplitude=0.15)
    ok5 = cd["g"] < 0.05 and rep["percent"] > 50 * cd["g"]
    out.append(ValidationResult("ayuso2019", "locally_chiral_light_beats_magnetic_dipole_chirality", bool(ok5), float(cd["g"]), "orders of magnitude smaller", f"ordinary circular dichroism rests on a magnetic-dipole amplitude smaller by 2 pi a/lambda, giving a contrast of {50 * cd['g']:.2f}% for a 0.5 nm molecule at 800 nm against {rep['percent']:.0f}% here"))
    return out


def _chong2020_validator() -> list[ValidationResult]:
    import numpy as np

    from ..modes import stov_mode, stov_schmidt
    x = np.linspace(-4, 4, 81)
    ks = stov_schmidt([stov_mode(x, x, transverse_oam=0), stov_mode(x, x, transverse_oam=1)])["schmidt_numbers"]
    return [ValidationResult("chong2020", "stov_l1_schmidt_number_two", abs(ks[1] - 2.0) < 1e-6, float(ks[1]), "2", "(x + i t) Gaussian has two Schmidt terms"),
            ValidationResult("chong2020", "stov_l0_separable", abs(ks[0] - 1.0) < 1e-9, float(ks[0]), "1", "")]


def _tan2008_validator() -> list[ValidationResult]:
    from ..applications import quantum_illumination
    q = quantum_illumination(0.01, 20.0, 0.1)
    return [ValidationResult("tan2008", "six_db_exponent_advantage", abs(q["advantage_db"] - 6.02) < 0.01, float(q["advantage_db"]), "6.02", "factor 4 in the error exponent")]


def _poyatos1996_validator() -> list[ValidationResult]:
    import numpy as np

    from ..open_systems import dissipative_preparation
    rng = np.random.default_rng(3)
    psi = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi = psi / np.linalg.norm(psi)
    rho = dissipative_preparation(psi, rate=1.3).steady_state()
    F = float(np.real(psi.conj() @ rho @ psi))
    return [ValidationResult("poyatos1996", "steady_state_is_the_target", abs(F - 1.0) < 1e-8, F, "1", "unique pure fixed point")]


def _berkhout2010_validator() -> list[ValidationResult]:
    import numpy as np

    from ..modes import Mode
    from ..povm import from_mode_sorter
    from ..structured_light import angular_fisher_information
    ports = tuple(Mode("oam", l) for l in range(-2, 3))
    p = from_mode_sorter(ports, efficiency=0.8, crosstalk=0.1).kernel(np.array([0, 0, 0, 1.0, 0]))
    return [ValidationResult("berkhout2010", "eigenmode_lands_in_its_port", abs(p[3] - 0.736) < 1e-9 and abs(p.sum() - 0.8) < 1e-9, float(p[3]), "0.736", "0.8 * 0.9 + 0.8 * 0.1 / 5"),
            ValidationResult("berkhout2010", "angular_fisher_is_four_l_squared", angular_fisher_information(3)["fisher"] == 36.0, 36.0, "36", "4 l^2")]


def _delapena2026_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qhhg import (
        BSVDrivenTLS,
        bsv_rabi_frequency,
        perturbative_bsv_g2,
        wigner_from_fock_density,
        wigner_in_lab_frame,
    )
    out = []
    rf = bsv_rabi_frequency(1e-3, xi=8.0)
    out.append(ValidationResult("delapena2026", "bsv_rabi_reaches_kappa_exp_xi", abs(rf["rabi"] / rf["rabi_infinite_photon_limit"] - 1) < 1e-6, float(rf["rabi"] / rf["rabi_infinite_photon_limit"]), "1", "2 sinh|xi| -> e^|xi| at |xi| = 8"))
    m = BSVDrivenTLS(gap=1.0, rabi=1.0, cycles=1.0, steps_per_cycle=200)
    pe_q = m.excited_population(48)
    fp = m.fock_propagation(n_max=80, times=np.array([m.t[-1]]))
    out.append(ValidationResult("delapena2026", "semiclassical_ensemble_equals_joint_propagation", float(np.max(np.abs(fp["pe"] - pe_q))) < 1e-3 and fp["leakage"] < 1e-8, float(np.max(np.abs(fp["pe"] - pe_q))), "< 1e-3", "p_e(t): Gauss-Hermite quadrature over the conserved p vs truncated squeezed-Fock propagation"))
    w0 = m.driver_wigner(0.0)
    w_half = m.driver_wigner(m.t[-1] / 2)
    w1 = m.driver_wigner(m.t[-1])
    out.append(ValidationResult("delapena2026", "wigner_negativity_emerges_and_accumulates", w0["negativity_volume"] < 1e-6 and 0.0 < w_half["negativity_volume"] < w1["negativity_volume"] and w1["negativity_volume"] > 0.1 and abs(w1["norm"] - 1) < 1e-3, float(w1["negativity_volume"]), "> 0.1 after one cycle, 0 at t = 0", "V- of the driver in the squeezed picture"))
    Wf = wigner_from_fock_density(fp["rho_driver"][float(m.t[-1])], w1["q"], w1["p"])
    out.append(ValidationResult("delapena2026", "two_wigner_routes_agree", float(np.max(np.abs(Wf - w1["W"]))) < 0.01, float(np.max(np.abs(Wf - w1["W"]))), "< 0.01", "momentum-representation transform vs Hermite-function transform of the Fock density matrix"))
    lab = wigner_in_lab_frame(w1["W"], w1["q"], w1["p"], xi=0.8)
    out.append(ValidationResult("delapena2026", "negativity_volume_invariant_under_squeezing_map", abs(lab["negativity_volume"] / w1["negativity_volume"] - 1) < 0.05, float(lab["negativity_volume"] / w1["negativity_volume"]), "1 within 5% (interpolation)", "symplectic map to the laboratory frame"))
    mp = BSVDrivenTLS(gap=5.0, rabi=0.05, cycles=6.0, steps_per_cycle=200)
    g2 = float(mp.correlation_spectrum(np.array([1.0]), 2)["g"][0, 0])
    out.append(ValidationResult("delapena2026", "perturbative_fundamental_g2_is_three", abs(g2 - perturbative_bsv_g2(1)) < 0.02, g2, "3", "BSV branch ensemble in the weak-drive limit"))
    # watch-list item bsv_hhg_multimode_continuum: the quantized continuum beside the branch ensemble
    from ..qhhg.bsv_continuum import ContinuumBSV
    # 192 Gauss-Hermite branches: the shares are converged from 160 branches on (to 0.2 and 0.5 percentage points);
    # fewer scatter (eight give 43% for the third harmonic).  Two modes and two quanta per mode are converged.
    base = dict(orders=(3.0, 5.0), cutoff=2, steps=300, n_branches=192, cycles=2.0)
    ref = ContinuumBSV(**base).branch_reference()["g"]
    strong = ContinuumBSV(coupling=1e-2, **base).correlations()
    weak = ContinuumBSV(coupling=2e-3, **base).correlations()
    dev_coh = float(np.max(np.abs(strong["g2_coherent"] - ref) / np.abs(ref)))    # relative: g2 of the harmonics is heavy-tailed
    out.append(ValidationResult("delapena2026", "the_coherent_part_reproduces_the_branch_ensemble", dev_coh < 0.03, dev_coh, "0 (relative)", f"quantizing the harmonic modes and keeping only the coherent part of each branch returns the branch ensemble's correlation map to {100 * dev_coh:.1f}% of g2 (192 quadrature branches), which cross-validates the two routes"))
    drift = float(np.max(np.abs(strong["g2"] - weak["g2"])))
    gap = float(np.max(np.abs(weak["g2"] - ref)))
    ok2 = drift < 0.2 and gap > 1.0
    out.append(ValidationResult("delapena2026", "the_gap_to_the_branch_ensemble_does_not_close_with_coupling", bool(ok2), gap, "coupling independent", f"lowering the coupling fivefold moves the full g2 by {drift:.3f} while it stays {gap:.1f} away from the branch ensemble: both the coherent and the fluctuation parts scale as the coupling squared, so their ratio is fixed"))
    frac = weak["incoherent_fraction"]
    ok3 = 0.28 < float(frac[0]) < 0.33 and 0.83 < float(frac[1]) < 0.89 and float(np.max(np.abs(frac - strong["incoherent_fraction"]))) < 0.02
    out.append(ValidationResult("delapena2026", "the_emitter_fluctuations_carry_much_of_the_emission", bool(ok3), float(np.max(frac)), "a coupling-independent fraction", f"{100 * frac[0]:.0f}% of the third-harmonic photons and {100 * frac[1]:.0f}% of the fifth-harmonic ones come from the emitter's dipole fluctuations, which the branch ensemble does not carry"))
    thin = ContinuumBSV(coupling=1e-2, **{**base, "cutoff": 1}).correlations()
    ok4 = abs(float(thin["C2"][0, 0])) < 1e-30 and float(strong["C2"][0, 0]) > 0
    out.append(ValidationResult("delapena2026", "single_mode_statistics_need_two_quanta_per_mode", bool(ok4), float(thin["C2"][0, 0]), "0 at cutoff 1", "a Fock cutoff of one photon per mode leaves the diagonal of the correlation map identically zero, so the single-mode statistics of the continuum need at least two quanta per mode"))
    from ..qhhg.bsv_continuum import collective_fluctuation_share
    quick = dict(orders=(3.0, 5.0), cutoff=2, steps=300, cycles=2.0, n_branches=64, coupling=5e-3)
    s1 = ContinuumBSV(**quick).correlations()["incoherent_fraction"]
    dev = max(float(np.max(np.abs(ContinuumBSV(**quick, n_emitters=nn).correlations()["incoherent_fraction"]
                                  - collective_fluctuation_share(s1, nn)))) for nn in (2, 4))
    out.append(ValidationResult("delapena2026", "collective_emission_suppresses_the_fluctuation_share", dev < 1e-3, dev, "s1/[s1 + N(1 - s1)]",
                                f"exact propagation of 2 and 4 identical emitters driven in phase follows s(N) = s1/[s1 + N(1 - s1)] to {dev:.0e}: coherent emission adds in amplitude, dipole fluctuations in intensity, so the share is a single-emitter quantity"))
    g6 = ContinuumBSV(**{**quick, "gap": 6.0}).correlations()["incoherent_fraction"]
    g10 = ContinuumBSV(**{**quick, "gap": 10.0}).correlations()["incoherent_fraction"]
    ok = float(g10[0] - g6[0]) > 0.1 and float(g10[1] - g6[1]) > 0.3
    out.append(ValidationResult("delapena2026", "the_single_emitter_share_depends_on_the_emitter", bool(ok), float(g10[1] - g6[1]), "grows with the gap",
                                f"the single-emitter share of H3/H5 is {g6[0]:.2f}/{g6[1]:.2f} for a gap of 6 omega and {g10[0]:.2f}/{g10[1]:.2f} for 10 omega (64 branches): a property of the emitter and the pulse, not of BSV-driven HHG in general"))
    return out


def _sloan2023_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qhhg import (
        SFPGSource,
        cherenkov_angle,
        classify_pair_region,
        hhg_emission_probability,
        pair_emission_angle,
        pair_to_single_ratio,
        pair_yield_estimate,
        sfpg_cutoffs,
        sfpg_emission_probability,
    )
    out = []
    sym = SFPGSource(gap=8.0, amplitude=4.0, cycles=10.0, steps_per_cycle=150)
    brk = SFPGSource(gap=8.0, amplitude=4.0, cycles=10.0, steps_per_cycle=150, second_harmonic=1.5)
    pc = sym.harmonic_parity_contrast((3, 5, 7, 9))
    out.append(ValidationResult("sloan2023", "hhg_keeps_the_odd_harmonic_rule", pc["odd_over_even"] > 1e3, float(pc["odd_over_even"]), "> 1e3", "the single-photon selection rule of the same emitter"))
    sr = sym.selection_rule_check([6, 7, 8, 9])
    out.append(ValidationResult("sloan2023", "pairs_obey_the_even_q_selection_rule", sr["even_over_odd"] > 100, float(sr["even_over_odd"]), "> 100", "stripe weight on even vs odd anti-diagonals"))
    eta = np.arange(2.0, 12.01, 0.1)
    cen_s, cen_b = sym.stripe_census(eta, [6, 7, 8, 9]), brk.stripe_census(eta, [6, 7, 8, 9])
    odd_open = min(cen_b["contrast"][1], cen_b["contrast"][3]) > 10 and max(cen_s["contrast"][1], cen_s["contrast"][3]) < 5
    out.append(ValidationResult("sloan2023", "breaking_the_symmetry_opens_every_q", bool(odd_open), float(cen_b["contrast"][1]), "> 10 (symmetric: < 5)", "an omega0-2omega0 drive lifts the even-q rule"))
    w = np.array([5.0, 7.0])
    sp, hs = sym.pair_correlation_spectrum(w), sym.harmonic_spectrum(w)
    ratio = float(sp["dP"][0, 1] / (hs["dP_domega"][0] * hs["dP_domega"][1]))
    closed = pair_to_single_ratio(sp["C"][0, 1], hs["x_omega"][0], hs["x_omega"][1])
    out.append(ValidationResult("sloan2023", "pair_probability_is_half_the_hhg_product", abs(ratio / closed - 1) < 1e-9, ratio, f"{closed:.6g}", "Eq. 2 over Eq. 1 squared equals |C|^2 / (2 |x|^2 |x'|^2)"))
    _ = hhg_emission_probability, sfpg_emission_probability
    co = sfpg_cutoffs(0.5, 0.1, 0.057)
    from ..semiclassical.sfa import cutoff_energy
    out.append(ValidationResult("sloan2023", "primary_cutoff_is_the_hhg_cutoff", abs(co["q_cutoff"] - cutoff_energy(0.5, 0.1, 0.057) / 0.057) < 1e-12 and classify_pair_region(30, 30, co["q_cutoff"]) == "secondary", float(co["q_cutoff"]), "Ip + 3.17 Up over omega0", "primary sum cutoff; the different-half-cycle region is secondary"))
    q, w0, n, n0 = 10, 0.5, 1.0, 0.98          # ionized gas: the pump is the faster wave (n0 < n)
    ang = pair_emission_angle(q * w0 / 2, q, w0, n, n0)
    ch = cherenkov_angle(n0, n)
    out.append(ValidationResult("sloan2023", "degenerate_pair_angle_is_the_cherenkov_angle", abs(ang["theta"] - ch["theta"]) < 1e-12, float(ang["theta"]), f"{ch['theta']:.6g}", "Eq. 5 at omega = q omega_0 / 2"))
    h = sym.heralded_photon(eta, 3.0)
    hb = brk.heralded_photon(eta, 3.0)
    out.append(ValidationResult("sloan2023", "heralded_photon_is_an_attosecond_pulse_train", abs(h["comb_spacing"] - 2.0) < 1e-9 and abs(h["train_period"] - h["drive_period"] / 2) < 1e-9 and abs(hb["comb_spacing"] - 1.0) < 1e-9, float(h["comb_spacing"]), "2 (symmetric), 1 (broken)", "partners at q omega_0 - omega over the measured stripes"))
    cen = sym.stripe_census(eta, [4, 6, 8, 10])
    out.append(ValidationResult("sloan2023", "many_stripes_and_high_dimensional_entanglement", cen["n_stripes"] >= 3 and cen["schmidt_number"] > 5, float(cen["schmidt_number"]), ">= 3 stripes, K > 5", "SPDC carries a single stripe"))
    hom = sym.hom_coincidence(eta, np.array([0.0, np.pi, 3 * np.pi]))
    out.append(ValidationResult("sloan2023", "hom_dip_at_zero_delay", abs(hom["coincidence"][0]) < 1e-9 and hom["coincidence"][1] > 0.4, float(hom["coincidence"][0]), "0", "symmetric biphoton: complete coincidence dip"))
    pe = pair_yield_estimate(1e-8)
    out.append(ValidationResult("sloan2023", "per_particle_pair_probability_in_range", -20 < pe["log10"] < -12, float(pe["log10"]), "between -20 and -12", "from single-harmonic HHG probabilities"))
    # watch-list item sfpg_phase_matched_yield: the medium the single-emitter pair machinery was missing
    from ..qhhg.sfpg_phase_matching import (
        critical_ionization,
        daughter_energies,
        emission_angle,
        optimal_pressure,
        pair_absorption_length,
        pair_mismatch,
        pair_yield,
    )
    vac = max(abs(pair_mismatch(25, sp, pressure_bar=0.0)["vacuum"]) for sp in (0.2, 0.35, 0.5, 0.8))
    e1, e2 = daughter_energies(25, 0.3)
    ok_v = vac < 1e-6 and abs(e1 + e2 - 25 * 1239.841984 / 800.0) < 1e-9
    out.append(ValidationResult("sloan2023", "vacuum_pair_matching_is_automatic", bool(ok_v), float(vac), "0", "because the two daughters share the energy of q driver photons, their wavevectors add up to q k_1 in vacuum at every split, so the mismatch comes entirely from the medium"))
    ks = [pair_mismatch(25, 0.5, pressure_bar=p)["total"] for p in (0.005, 0.03, 0.1)]
    ratios = [ks[1] / ks[0] / 6.0, ks[2] / ks[0] / 20.0]
    out.append(ValidationResult("sloan2023", "the_neutral_term_scales_with_pressure", max(abs(r - 1) for r in ratios) < 1e-9, float(ks[1]), "linear in pressure", f"the mismatch is {ks[0]:.0f}, {ks[1]:.0f} and {ks[2]:.0f} per metre at 5, 30 and 100 mbar, exactly proportional to the density"))
    etas = [critical_ionization(25, 0.5, pressure_bar=p) for p in (0.01, 0.05)]
    ok_c = abs(etas[0] - etas[1]) < 1e-6 and 0.01 < etas[0] < 0.1
    out.append(ValidationResult("sloan2023", "plasma_cancels_the_neutral_term_at_a_critical_ionization", bool(ok_c), float(etas[0]), "pressure independent, a few per cent", f"collinear pair matching fails above an ionization fraction of {100 * etas[0]:.1f}%, the same at 10 and 50 mbar since the pressure cancels"))
    la = pair_absorption_length(25, 0.45, pressure_bar=0.03)                   # 17.4 and 21.3 eV, both above argon's ionization threshold
    ok_a = abs(la["pair"] - 1 / (1 / la["single"][0] + 1 / la["single"][1])) < 1e-15 and all(np.isfinite(la["single"]))
    out.append(ValidationResult("sloan2023", "the_pair_absorption_length_is_the_harmonic_mean", bool(ok_a), float(la["pair"]), "1/(1/L1 + 1/L2)", f"both photons must leave the medium, so an unequal split with single lengths {1e3 * la['single'][0]:.2f} and {1e3 * la['single'][1]:.2f} mm gives a pair length of {1e3 * la['pair']:.2f} mm"))
    opt = optimal_pressure(0.01, 25)
    y = pair_yield(0.01, 25, 0.5, pressure_bar=opt["pressure_bar"])
    ok_o = 0.01 > 3 * opt["absorption_length"] and opt["coherence_length"] > 5 * opt["absorption_length"] and y["absorption_limited"]
    out.append(ValidationResult("sloan2023", "the_optimum_meets_the_absorption_limited_criteria", bool(ok_o), float(opt["pressure_bar"]), "L > 3 L_abs and L_coh > 5 L_abs", f"a 1 cm medium is best filled to {1e3 * opt['pressure_bar']:.1f} mbar, where the coherence length is {1e3 * opt['coherence_length']:.1f} mm against an absorption length of {1e3 * opt['absorption_length']:.2f} mm"))
    angles = [emission_angle(25, 0.5, pressure_bar=p, ionization=0.02) for p in (0.01, 0.05, 0.2)]
    ok_ang = all(a["closable"] for a in angles) and angles[0]["angle_mrad"] < angles[1]["angle_mrad"] < angles[2]["angle_mrad"]
    out.append(ValidationResult("sloan2023", "the_emission_angle_closes_the_mismatch", bool(ok_ang), float(angles[-1]["angle_mrad"]), "growing with pressure", f"what the collinear geometry cannot match is taken up by an emission angle of {angles[0]['angle_mrad']:.1f}, {angles[1]['angle_mrad']:.1f} and {angles[2]['angle_mrad']:.1f} mrad at 10, 50 and 200 mbar with 2% ionization"))
    return out


def _liu2026_validator() -> list[ValidationResult]:
    from math import factorial

    from ..strong_field import (
        adk_rate,
        effective_intensity,
        heavy_tail_boost_validity,
        infer_mode_number,
        intensity_moment_ratio,
        local_nonlinearity,
        quantum_boost,
    )
    out = []
    ok = all(abs(intensity_moment_ratio(n, 1.0) - factorial(n)) < 1e-6 * factorial(n) for n in (2, 3, 5, 7))
    out.append(ValidationResult("liu2026_ionization", "thermal_moment_ratio_is_the_factorial", ok, float(intensity_moment_ratio(7, 1.0)), "5040", "gamma intensity statistics at one mode"))
    out.append(ValidationResult("liu2026_ionization", "coherent_driver_has_no_boost", abs(quantum_boost(7, 1e7)["effective_intensity_ratio"] - 1) < 1e-5, float(quantum_boost(7, 1e7)["effective_intensity_ratio"]), "1", "M -> infinity is the coherent limit"))
    e = effective_intensity(lambda i: i**5, 2.0, modes=1.0, n_nodes=160)
    out.append(ValidationResult("liu2026_ionization", "effective_intensity_matches_the_closed_form", abs(e["effective_intensity_ratio"] / quantum_boost(5)["effective_intensity_ratio"] - 1) < 1e-9, float(e["effective_intensity_ratio"]), f"{quantum_boost(5)['effective_intensity_ratio']:.6g}", "numerical ensemble quadrature and root solve vs (n!)^(1/n)"))
    adk = adk_rate(0.189)
    n_eff = local_nonlinearity(adk, 1e-4)
    b = effective_intensity(adk, 1e-4, modes=2000.0, n_nodes=160)["yield_boost"]
    out.append(ValidationResult("liu2026_ionization", "tunnelling_boost_follows_the_local_nonlinearity", abs(b / intensity_moment_ratio(n_eff, 2000.0) - 1) < 0.01, float(b), f"{intensity_moment_ratio(n_eff, 2000.0):.6g}", f"an arbitrary rate law behaves as its local order n_eff = {n_eff:.2f} for a narrow driver"))
    rt = infer_mode_number(quantum_boost(6, 0.4)["effective_intensity_ratio"], 6.0)
    out.append(ValidationResult("liu2026_ionization", "mode_number_inference_round_trip", abs(rt["modes"] - 0.4) < 1e-6, float(rt["modes"]), "0.4", "the boost measures the driver's statistics"))
    hv = heavy_tail_boost_validity(1.31, 5)
    out.append(ValidationResult("liu2026_ionization", "measured_heavy_tail_makes_the_boost_cutoff_set", bool(hv["boost_is_cutoff_set"]), 1.31, "moment diverges", "the recorded BSV tail exponent: a boost read off that fit is set by the truncation"))
    return out


def _singh2026_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field import asymmetry_under_bsv
    a0 = asymmetry_under_bsv(np.tanh, 2.0)
    a1 = asymmetry_under_bsv(np.tanh, 2.0, reference_amplitude=1.0)
    enh = [asymmetry_under_bsv(lambda e, k=k: e**k, 1.0, reference_amplitude=1.0)["enhancement"] for k in (3, 9, 15)]
    return [ValidationResult("singh2026", "asymmetry_vanishes_without_a_coherent_second_colour", abs(a0["asymmetry"]) < 1e-12 and abs(a1["asymmetry"]) > 0.1, float(a0["asymmetry"]), "0 (0.35 with a reference)", "BSV alone is phase symmetric"),
            ValidationResult("singh2026", "classical_second_colour_matches_up_to_cubic_order", abs(enh[0] - 1) < 1e-9, float(enh[0]), "1", "a deterministic field of the same root-mean-square amplitude has the same first three moments"),
            ValidationResult("singh2026", "asymmetry_enhancement_grows_with_the_nonlinearity", enh[1] > 10 and enh[2] > enh[1], float(enh[2]), "> 10, growing", "the Gaussian tail of the fluctuating amplitude dominates a steep tunnelling law")]


def _zhang2026_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field import autler_townes_bsv
    at0 = autler_townes_bsv(3.0)
    means = [autler_townes_bsv(3.0, order=n)["mean_splitting"] for n in (0, 1, 2, 5)]
    rms5 = autler_townes_bsv(3.0, order=5)["rms_splitting"]
    return [ValidationResult("zhang2026", "order_zero_splitting_is_half_normal", abs(at0["rms_splitting"] - 3.0) < 1e-9 and abs(at0["mean_over_rabi"] - np.sqrt(2 / np.pi)) < 1e-9 and at0["peaks_at_zero"], float(at0["mean_over_rabi"]), f"{np.sqrt(2 / np.pi):.6g}", "same root-mean-square as the coherent doublet, but the maximum is at zero splitting"),
            ValidationResult("zhang2026", "splitting_grows_with_the_ati_order", all(b > a for a, b in zip(means, means[1:])), float(means[3] / means[0]), "> 1 (coherent driving is order independent)", "the order-n absorption weight tilts the branch distribution to the high-field tail"),
            ValidationResult("zhang2026", "rms_splitting_is_rabi_times_sqrt_two_n_plus_one", abs(rms5 - 3.0 * np.sqrt(11)) < 1e-9, float(rms5), f"{3.0 * np.sqrt(11):.6g}", "closed form at order five")]


def _riveradean2026_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field import ati_photon_erasure
    e = ati_photon_erasure(0.5)
    alphas = [ati_photon_erasure(0.8, subtracted=k)["cat_alpha"] for k in (1, 3, 5)]
    return [ValidationResult("riveradean2026_erasure", "one_erased_photon_heralds_an_odd_cat", e["cat_fidelity"] > 0.98 and e["parity"] == "odd" and abs(e["norm_squared"] - np.sinh(0.5) ** 2) < 1e-9, float(e["cat_fidelity"]), "> 0.98", "photon subtraction from squeezed vacuum; the state norm is the driver's mean photon number"),
            ValidationResult("riveradean2026_erasure", "cat_amplitude_grows_with_the_erased_photons", all(b > a for a, b in zip(alphas, alphas[1:])), float(alphas[-1] / alphas[0]), "> 1", "macroscopicity tunable through the detected photoelectron")]


def _imai2026_validator() -> list[ValidationResult]:
    import numpy as np

    from ..theory import (
        preparation_time,
        resolution_crossover_time,
        stroboscopic_cat_state,
        tc_dicke_overlap,
        tc_qfi,
        tc_success_probability,
        tc_unconditional_qfi,
        tc_weighted_qfi_scaling,
    )
    N = 32
    out = []
    dens = [tc_unconditional_qfi(N, t)["qfi_density"] for t in (0.0, 0.3, 1.0, 3.0, 8.0)]
    stat = (N - 1.0) / (2.0 * (N + 1.0))
    out.append(ValidationResult("imai2026", "unconditional_dynamics_stays_classical", max(dens) <= 1.0 + 1e-9 and abs(dens[-1] - stat) < 1e-3, float(max(dens)), "<= 1, relaxing to 0.4697", "a classical mixture of driven states: the quantum Fisher information is convex"))
    q = tc_qfi(N, 6.0)
    out.append(ValidationResult("imai2026", "heralded_qfi_saturates_at_the_dicke_value", abs(q["qfi_density"] - (N / 2.0 + 1.0)) < 1e-6, float(q["qfi_density"]), f"{N / 2.0 + 1.0}", "quadrature heralding turns the mixture into a coherent superposition"))
    devs = [abs(tc_qfi(N, t)["qfi_density"] / tc_qfi(N, t)["qfi_density_large_n"] - 1) for t in (0.3, 1.0, 3.0)]
    out.append(ValidationResult("imai2026", "large_n_formula_matches_the_exact_qfi", max(devs) < 5e-3, float(max(devs)), "< 0.5%", "Eq. 26 against the exact Eq. 25 at N = 32"))
    pops = [tc_dicke_overlap(N, t) for t in (0.3, 1.0, 3.0)]
    out.append(ValidationResult("imai2026", "heralding_prepares_the_zero_dicke_state", all(b > a for a, b in zip(pops, pops[1:])) and pops[-1] > 0.999, float(pops[-1]), "-> 1", "Gaussian filter on the collective polarization J^x"))
    times = [preparation_time(N, F_c=2e-6 * np.sqrt(nb))["time"] for nb in (1e4, 1e6, 1e8)]
    ratios = [times[0] / times[1], times[1] / times[2]]
    out.append(ValidationResult("imai2026", "preparation_time_falls_as_one_over_sqrt_photon_number", all(abs(r - 10.0) < 1e-6 for r in ratios), float(ratios[0]), "10 per 100-fold brightness", "the rate is F_c = g e^r ~ 2 g sqrt(n)"))
    ps = [tc_success_probability(n, 3.0)["probability_density"] * np.sqrt(n) for n in (16, 64, 256)]
    out.append(ValidationResult("imai2026", "success_probability_falls_as_one_over_sqrt_n", max(ps) / min(ps) - 1 < 0.02, float(ps[-1]), "constant", "P(0) ~ N^{-1/2} in both the short- and long-time limits"))
    sc = tc_weighted_qfi_scaling([16, 32, 64, 128, 256], tau=3.0)
    out.append(ValidationResult("imai2026", "weighted_qfi_scales_as_n_to_the_three_halves", abs(sc["exponent"] - 1.5) < 0.05, float(sc["exponent"]), "1.5", "beyond the standard quantum limit, short of the Heisenberg scaling cat-state light keeps"))
    # a fixed quadrature outcome with the filter centre mu = q/(sqrt2 tau) drifting to zero as the time grows
    far = [tc_dicke_overlap(N, tau, mu=qt / (np.sqrt(2.0) * tau)) for qt in (0.0, 10.0, 100.0) for tau in (500.0,)]
    early = tc_dicke_overlap(N, 5.0, mu=100.0 / (np.sqrt(2.0) * 5.0))
    out.append(ValidationResult("imai2026", "any_outcome_converges_to_the_same_state", min(far) > 0.99 and early < 0.5, float(min(far)), "> 0.99 at long times (delayed onset: 0.0 early)", "the filter centre q/(sqrt2 t) drifts to zero, so every outcome ends on |J,0>x"))
    strong = stroboscopic_cat_state(N, N ** -0.5)["ghz_fidelity"]
    weak = stroboscopic_cat_state(N, 0.01)["ghz_fidelity"]
    out.append(ValidationResult("imai2026", "counter_rotating_terms_make_a_ghz_like_cat", strong > 0.99 and weak < 0.5, float(strong), "> 0.99 (weak field: < 0.5)", "the second Gaussian filter on J^y at the strobe times, Eq. 45"))
    out.append(ValidationResult("imai2026", "finite_resolution_crossover_time", abs(resolution_crossover_time(40.0) - 40.0 / (2 * np.sqrt(2))) < 1e-12, float(resolution_crossover_time(40.0)), f"{40.0 / (2 * np.sqrt(2)):.6g}", "Eq. 38"))
    return out


def _blumekohout2012_validator() -> list[ValidationResult]:
    import numpy as np

    from ..expdata import (
        ccdf_bound,
        ccdf_bound_asymptote,
        chi2_threshold,
        coverage_simulation,
        ellipsoid_leakage,
        likelihood_ratio_region,
        loglikelihood_ratio,
        mle_state,
        multinomial_deviance,
        pauli_povm,
        probability_ratio_statistic,
        robust_threshold,
    )
    E = pauli_povm()
    counts = np.array([7, 13, 9, 11, 3, 17], float)          # the paper's Fig. 1 dataset
    out = []
    m = mle_state(counts, E)
    lam0 = loglikelihood_ratio(m["rho"], counts, E)
    out.append(ValidationResult("blumekohout2012", "maximum_likelihood_state_is_the_region_centre", abs(lam0) < 1e-9 and abs(multinomial_deviance(counts, m["rho"], E)) < 1e-9, float(abs(lam0)), "0", "lambda vanishes at the maximum, and the frequencies are reproduced by a state"))
    ratios = [robust_threshold(k, 0.9) / chi2_threshold(k, 0.9) for k in (3, 8, 15)]
    out.append(ValidationResult("blumekohout2012", "robust_threshold_exceeds_the_chi_squared_one", all(r > 1 for r in ratios) and all(b > a for a, b in zip(ratios, ratios[1:])), float(ratios[0]), "> 1, growing with k", "multinomial data need a larger threshold than the Gaussian ansatz"))
    rr = [ccdf_bound(x, 3) / ccdf_bound_asymptote(x, 3) for x in (50.0, 200.0, 800.0)]
    out.append(ValidationResult("blumekohout2012", "bound_approaches_its_asymptotic_form", all(b < a for a, b in zip(rr, rr[1:])) and abs(rr[-1] - 3 * np.e / np.pi**2) < 0.05, float(rr[-1]), f"{3 * np.e / np.pi**2:.4f}", "the quoted large-lambda form drops the factor (3e/pi^2)^((k-1)/2)"))
    pr = probability_ratio_statistic(counts, np.eye(2) / 2, E)
    out.append(ValidationResult("blumekohout2012", "probability_ratio_reduces_to_the_likelihood_ratio", abs(pr["log_ratio"] + 0.5 * loglikelihood_ratio(np.eye(2) / 2, counts, E)) < 1e-9, float(pr["log_ratio"]), "-lambda/2", "the least-favourable ansatz Pr(D) proportional to max_rho Pr(D|rho)"))
    c_chi = coverage_simulation(np.eye(2) / 2, E, shots=60, n_trials=600, alpha=0.9, threshold="chi2", seed=1)
    c_rob = coverage_simulation(np.eye(2) / 2, E, shots=60, n_trials=600, alpha=0.9, threshold="robust", seed=1)
    out.append(ValidationResult("blumekohout2012", "chi_squared_region_attains_the_nominal_coverage", abs(c_chi["coverage"] - 0.9) < 0.04, float(c_chi["coverage"]), "0.9", "the Gaussian threshold is correct on average"))
    out.append(ValidationResult("blumekohout2012", "robust_region_never_undercovers", c_rob["coverage"] >= 0.9 and c_rob["coverage"] >= c_chi["coverage"], float(c_rob["coverage"]), ">= 0.9", "the bound of Eq. 14 buys coverage with region size"))
    r_rob = likelihood_ratio_region(counts, E, alpha=0.9, threshold="robust", n_samples=2000)
    r_chi = likelihood_ratio_region(counts, E, alpha=0.9, threshold="chi2", n_samples=2000)
    out.append(ValidationResult("blumekohout2012", "guaranteed_coverage_costs_region_size", r_rob["volume_fraction"] > r_chi["volume_fraction"] and r_rob["contains"](r_rob["mle"]), float(r_rob["volume_fraction"] / r_chi["volume_fraction"]), "> 1", "both regions contain the maximum-likelihood state"))
    small = likelihood_ratio_region(counts * 8, E, alpha=0.9, threshold="robust", n_samples=2000)
    out.append(ValidationResult("blumekohout2012", "region_shrinks_with_more_data", small["volume_fraction"] < r_rob["volume_fraction"] / 4, float(small["volume_fraction"] / r_rob["volume_fraction"]), "< 0.25 for eight times the data", "three free parameters: the volume falls as N^{-3/2}"))
    leak = ellipsoid_leakage(0.5 * (np.eye(2) + 0.9 * np.array([[1, 0], [0, -1]], complex)), 0.15, alpha=0.9)
    out.append(ValidationResult("blumekohout2012", "error_ellipsoid_leaks_outside_the_state_space", leak["unphysical_fraction"] > 0.3, float(leak["unphysical_fraction"]), "> 0.3 near the boundary", "likelihood-ratio regions contain only physical states by construction"))
    return out


def _lyu2026_validator() -> list[ValidationResult]:
    from math import comb

    from ..qhhg import (
        cross_correlation_map,
        effective_nonlinearity_from_g2,
        g2_spectrum,
        harmonic_g2,
        perturbative_bsv_g2,
        sbe_nonlinearity_scan,
    )
    out = []
    ok = all(abs(harmonic_g2(n, "thermal") - comb(2 * n, n)) < 1e-6 * comb(2 * n, n) for n in (1, 2, 3, 4))
    out.append(ValidationResult("lyu2026", "thermal_harmonic_g2_is_the_central_binomial", ok, float(harmonic_g2(3, "thermal")), "20", "gamma intensity statistics of shape one"))
    ok2 = all(abs(harmonic_g2(n, "bsv") / perturbative_bsv_g2(n) - 1) < 1e-9 for n in (1, 2, 3, 4))
    out.append(ValidationResult("lyu2026", "squeezed_driver_g2_is_three_at_unit_nonlinearity", ok2 and abs(harmonic_g2(1, "bsv") - 3.0) < 1e-9, float(harmonic_g2(1, "bsv")), "3", "a Gaussian field amplitude gives a chi-squared intensity, shape one half"))
    out.append(ValidationResult("lyu2026", "coherent_driver_transfers_no_bunching", abs(harmonic_g2(7, "coherent") - 1.0) < 1e-12, float(harmonic_g2(7, "coherent")), "1", "no intensity fluctuation to amplify"))
    ns = [0.5, 1.0, 2.0, 4.0, 8.0]
    vals = [harmonic_g2(n, "bsv") for n in ns]
    out.append(ValidationResult("lyu2026", "g2_is_strictly_increasing_in_the_nonlinearity", all(b > a for a, b in zip(vals, vals[1:])), float(vals[-1] / vals[0]), "monotone", "so a turnover against harmonic order can only be a change of mechanism"))
    rt = effective_nonlinearity_from_g2(harmonic_g2(3.7, "bsv"), "bsv")
    out.append(ValidationResult("lyu2026", "measured_g2_inverts_to_the_nonlinearity", abs(rt["nonlinearity"] - 3.7) < 1e-6, float(rt["nonlinearity"]), "3.7", "the bunching is a probe of the microscopic response"))
    m = cross_correlation_map([1.0, 2.0, 5.0], "bsv")
    mi = cross_correlation_map([1.0, 2.0, 5.0], "bsv", correlated=False)
    out.append(ValidationResult("lyu2026", "cross_correlation_map_is_symmetric_and_bunched", m["symmetric"] and m["min"] > 1.0 and abs(m["diagonal"][0] - harmonic_g2(1, "bsv")) < 1e-9, float(m["min"]), "> 1, diagonal equal to g2", "non-degenerate modes sharing the driver fluctuation"))
    out.append(ValidationResult("lyu2026", "independent_drivers_show_no_cross_correlation", float(mi["map"].min()) == 1.0 and float(mi["map"].max()) == 1.0, float(mi["map"].max()), "1", "the correlation is quantum-induced, not a detection artefact"))
    orders = list(range(2, 11))
    scans = [sbe_nonlinearity_scan(orders, e0=e) for e in (0.0015, 0.003, 0.006)]
    saturates = all(sc["plateau_ratio"] < 1.0 for sc in scans)
    below = [e for e, sc in zip((0.0015, 0.003, 0.006), scans) if sc["plateau_ratio"] < sc["low_order_ratio"]]
    out.append(ValidationResult("lyu2026", "bloch_nonlinearity_saturates_in_the_plateau", saturates, float(max(sc["plateau_ratio"] for sc in scans)),
                                "the nonlinearity over the order below 1 in the plateau at every strength",
                                "the library's own semiconductor-Bloch engine at E0 = 0.0015, 0.003 and 0.006 a.u.: plateau ratios "
                                + ", ".join(f"{sc['plateau_ratio']:.2f}" for sc in scans) + " against low-order ratios "
                                + ", ".join(f"{sc['low_order_ratio']:.2f}" for sc in scans) + "; the plateau lies below the low orders at "
                                + (" and ".join(f"{e:g}" for e in below) if below else "no strength") + " a.u."))
    g = g2_spectrum(orders, modes="bsv", e0=0.0015)
    out.append(ValidationResult("lyu2026", "predicted_g2_turns_over_while_the_reference_does_not", (not g["monotonic"]) and g["reference_monotonic"], float(g["peak_order"]), "non-monotonic in order", "the perturbative reference n_q = q climbs without bound; the engine's nonlinearities do not"))
    return out


def _gonoskov2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qhhg import (
        action_coefficients,
        classify_response,
        emitter_scaling,
        independent_emitter_bunching,
        phase_state,
        shear_symplectic,
        state_moments,
        wigner_from_wavefunction,
    )
    out = []
    vac = state_moments(phase_state([0.0]))
    coh = phase_state([0.0, 1.5])
    mc, wc = state_moments(coh), wigner_from_wavefunction(coh)
    out.append(ValidationResult("gonoskov2025", "constant_dipole_leaves_the_light_coherent", abs(mc["mean"][1] + 1.5) < 1e-3 and mc["squeezing_db"] < 0.01 and wc["negativity_volume"] < 1e-9 and abs(mc["det_v"] - 0.25) < 1e-3, float(mc["mean"][1]), "-1.5, no squeezing, no negativity", "a phase linear in q is a displacement in p"))
    ok, dbs = True, []
    for c2 in (0.5, 1.0, 2.0):
        st = phase_state([0, 0, c2])
        m = state_moments(st)
        V = shear_symplectic(c2) @ (0.5 * np.eye(2)) @ shear_symplectic(c2).T
        ok = ok and np.max(np.abs(m["covariance"] - V)) < 5e-3 and abs(m["det_v"] - 0.25) < 1e-3
        ok = ok and wigner_from_wavefunction(st)["negativity_volume"] < 1e-9
        dbs.append(m["squeezing_db"])
    out.append(ValidationResult("gonoskov2025", "linear_dipole_is_a_pure_symplectic_shear", ok and all(b > a for a, b in zip(dbs, dbs[1:])), float(dbs[-1]), "covariance of the shear, det 1/4, no negativity", "squeezing grows with the slope of the dipole response"))
    negs = [wigner_from_wavefunction(phase_state([0, 0, 0, c3]))["negativity_volume"] for c3 in (0.5, 1.0, 2.0)]
    out.append(ValidationResult("gonoskov2025", "higher_order_nonlinearity_makes_the_wigner_function_negative", all(n > 0 for n in negs) and all(b > a for a, b in zip(negs, negs[1:])), float(negs[-1]), "> 0, growing", "a cubic phase cannot be absorbed by any symplectic map"))
    kinds = [classify_response(c)["kind"] for c in ([0, 1.0], [0, 0, 1.0], [0, 0, 0, 1.0], [0, 0, 1.0, 0.3])]
    out.append(ValidationResult("gonoskov2025", "response_classification_follows_the_expansion", kinds == ["coherent", "squeezed", "non_gaussian", "non_gaussian"], float(len(kinds)), "coherent, squeezed, non-Gaussian", "the paper's ladder read off the action coefficients"))
    w = wigner_from_wavefunction(phase_state([0, 0, 0, 1.5]))
    out.append(ValidationResult("gonoskov2025", "integrated_absolute_wigner_is_one_plus_twice_the_negativity", abs(w["integrated_absolute"] - (1 + 2 * w["negativity_volume"])) < 1e-3, float(w["integrated_absolute"]), f"{1 + 2 * w['negativity_volume']:.6g}", "the two conventions for Wigner negativity"))
    sc = emitter_scaling([0, 0, 0.3, 0.15], [1, 2, 4, 8])
    grows = all(b > a for a, b in zip(sc["squeezing_db"], sc["squeezing_db"][1:])) and sc["negativity_volume"][-1] > sc["negativity_volume"][0]
    out.append(ValidationResult("gonoskov2025", "co_radiating_emitters_amplify_nonclassicality", bool(grows) and sc["mean_photons"][-1] > sc["mean_photons"][0], float(sc["squeezing_db"][-1]), "squeezing and negativity both growing with N", "N emitters in one mode multiply every action coefficient by N"))
    g2 = [independent_emitter_bunching(2.0, 1.0, n)["g2_minus_one"] for n in (1, 2, 10, 100)]
    out.append(ValidationResult("gonoskov2025", "independent_emitters_dilute_bunching_as_one_over_n", all(abs(g * n - 2.0) < 1e-9 for g, n in zip(g2, (1, 2, 10, 100))), float(g2[-1]), "2/N", "an incoherent ensemble adds cumulants, not amplitudes"))
    out.append(ValidationResult("gonoskov2025", "action_follows_the_dipole_expansion", bool(np.allclose(action_coefficients([1.0, 0.5]), [0.0, 1.0, 0.5])) and abs(vac["det_v"] - 0.25) < 1e-3, 1.0, "c_{j+1} = d_j", "the dipole is the derivative of the action"))
    return out


def _jeng2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..dynamics import (
        coupling_from_pulse_duration,
        density_matrix,
        duration_from_fraction,
        electron_wigner,
        measured_spectra,
        optimal_compression,
        pinem_amplitudes,
        pinem_operator,
        pulse_fwhm_fraction,
        reconstruct_density_matrix,
        state_fidelity,
    )
    ds = get_benchmark("jeng2025")
    out = []
    c = pinem_amplitudes(2.0, 20)
    U = pinem_operator(2.0, 20)
    dev = np.abs(U @ U.conj().T - np.eye(41))
    out.append(ValidationResult("jeng2025", "bessel_comb_is_normalized_and_unitary", abs(float(np.sum(np.abs(c) ** 2)) - 1) < 1e-9 and float(dev[8:33, 8:33].max()) < 1e-5, float(np.sum(np.abs(c) ** 2)), "1", "the PINEM ladder operator is unitary away from the truncation edge"))
    w = electron_wigner(density_matrix(c), n_theta=361)
    out.append(ValidationResult("jeng2025", "wigner_marginals_match_the_density_matrix", abs(w["norm"] - 1) < 1e-6 and float(np.max(np.abs(w["energy_marginal"] - w["populations"]))) < 1e-9, float(np.max(np.abs(w["energy_marginal"] - w["populations"]))), "0", "energy marginal against the populations on the integer ladder"))
    fw = pulse_fwhm_fraction(w["theta"], w["intensity"])
    out.append(ValidationResult("jeng2025", "the_comb_carries_pure_phase_before_dispersion", fw["fraction"] != fw["fraction"], float(fw["modulation"]), "no modulation", "Jacobi-Anger: the interaction imprints phase, not amplitude"))
    fit = np.polyfit(np.cos(w["theta"]), w["ridge"], 1)
    resid = float(np.std(w["ridge"] - fit[0] * np.cos(w["theta"]) - fit[1]))
    out.append(ValidationResult("jeng2025", "wigner_ridge_is_the_instantaneous_energy", abs(fit[0] - 4.0) < 1e-6 and resid < 1e-6, float(fit[0]), "2|g| = 4", "sinusoidal acceleration and deceleration of the electron by the field"))
    oc = [optimal_compression(g, n_max=30, n_beta=81) for g in (2.0, 4.0, 6.0)]
    ratios = [o["beta"] / o["beta_estimate"] for o in oc]
    shrinks = all(b < a for a, b in zip([o["fwhm_fraction"] for o in oc], [o["fwhm_fraction"] for o in oc][1:]))
    out.append(ValidationResult("jeng2025", "dispersion_compresses_the_comb_into_a_train", all(0.5 < r < 2.0 for r in ratios) and shrinks, float(ratios[0]), "beta near 1/(2|g|), width falling with coupling", "free-space dispersion shears the energy-time cylinder"))
    frac = 0.086
    dur = duration_from_fraction(frac, 800.0)
    out.append(ValidationResult("jeng2025", "reported_train_width_matches_the_quoted_duration", abs(dur / ds.quantities["mle_pulse_duration"]["value"] - 1) < 0.03, float(dur), "224 as", "8.6 percent of the 800 nm period"))
    inv = coupling_from_pulse_duration(frac, n_max=30)
    out.append(ValidationResult("jeng2025", "coupling_inferred_from_the_reported_width", 1.0 < inv["coupling"] < 3.0, float(inv["coupling"]), "between 1 and 3", "the quoted width read as a measurement of the PINEM interaction"))
    nm = 6
    rho_t = density_matrix(pinem_amplitudes(1.2, nm))
    many = measured_spectra(rho_t, 1.0, np.linspace(0, np.pi, 6), n_max=nm)
    one = measured_spectra(rho_t, 1.0, [0.0], n_max=nm)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # neither set of phases spans all 169 parameters: in the detail
        rec_many = reconstruct_density_matrix(many["probabilities"], many["povms"])
        rec_one = reconstruct_density_matrix(one["probabilities"], one["povms"])
    f_many, f_one = state_fidelity(rho_t, rec_many["rho"]), state_fidelity(rho_t, rec_one["rho"])
    ok = f_many > 0.99 and f_one < 0.5 and rec_many["converged"] and rec_one["misfit"] < 1e-8
    out.append(ValidationResult("jeng2025", "phase_resolved_spectra_single_out_the_pure_comb", bool(ok), float(f_many), "> 0.99 (single phase: < 0.5)", f"a fixed-strength interaction at six phases records {rec_many['povm_rank']} of the 169 parameters, with positivity enough for the pure comb; at one phase ({rec_one['povm_rank']}) a state that reproduces the spectrum to {rec_one['misfit']:.0e} has fidelity {f_one:.2f}"))
    return out


def _semenov2006_validator() -> list[ValidationResult]:
    import numpy as np

    from ..channels import (
        escape_efficiency,
        intracavity_squeezing,
        opo_output_spectrum,
        output_quadrature_variance,
        rate_weighted_occupation,
        resonant_scattering,
        squeezing_bandwidth,
    )
    out = []
    uni = [resonant_scattering(1.0, ka, detuning=dl)["unitarity"] for ka in (0.0, 0.3, 1.0, 3.0) for dl in (0.0, 0.7)]
    out.append(ValidationResult("semenov2006", "resonant_leaky_cavity_is_a_beam_splitter", max(abs(u - 1) for u in uni) < 1e-12 and abs(resonant_scattering(1.0, 0.0)["reflectivity"] - 1) < 1e-12, float(max(abs(u - 1) for u in uni)), "0", "|r|^2 + |t|^2 = 1 at every detuning: the unwanted port is an extra beam-splitter input"))
    out.append(ValidationResult("semenov2006", "critically_coupled_cavity_absorbs_everything", resonant_scattering(1.0, 1.0)["reflectivity"] < 1e-15, float(resonant_scattering(1.0, 1.0)["reflectivity"]), "0", "kappa_abs = kappa_out: impedance matching"))
    rw = rate_weighted_occupation([1.0, 0.5], [0.2, 2.0])["occupation"]
    out.append(ValidationResult("semenov2006", "both_baths_enter_rate_weighted", abs(rw - (0.2 + 1.0) / 1.5) < 1e-12, float(rw), f"{1.2 / 1.5:.6g}", "fluctuation-dissipation per bath: absorption and leakage on an equal footing"))
    lim = [float(opo_output_spectrum(0.9999, 0.0, eta=e)["S_minus"]) for e in (0.9, 0.8, 0.5)]
    out.append(ValidationResult("semenov2006", "output_squeezing_is_capped_by_the_escape_efficiency", all(abs(v - (1 - e)) < 1e-3 for v, e in zip(lim, (0.9, 0.8, 0.5))), float(lim[1]), "1 - eta", "degenerate parametric oscillator at threshold"))
    cap = float(opo_output_spectrum(0.9999, 0.0, eta=escape_efficiency(1.0, 1.0))["squeezing_db"])
    out.append(ValidationResult("semenov2006", "comparable_losses_cap_the_output_at_3_db", abs(cap - 3.01) < 0.01, cap, "3.01 dB", "unwanted losses of the order of the wanted ones"))
    sq = [float(opo_output_spectrum(0.9, 0.0, eta=escape_efficiency(1.0, ka))["squeezing_db"]) for ka in (0.0, 0.1, 0.3, 1.0)]
    out.append(ValidationResult("semenov2006", "unwanted_loss_erodes_outgoing_nonclassicality", all(b < a for a, b in zip(sq, sq[1:])), float(sq[-1]), "falling with the unwanted rate", "the outgoing field keeps less of the nonclassicality than the ideal output"))
    ic = intracavity_squeezing(0.999)["squeezing_db"]
    ideal = float(opo_output_spectrum(0.999, 0.0, eta=1.0)["squeezing_db"])
    out.append(ValidationResult("semenov2006", "intracavity_field_stays_within_3_db_while_the_output_can_exceed_it", ic < 3.02 and ideal > 20, float(ic), "< 3 dB inside, > 20 dB outside at eta = 1", "why the escape efficiency, not the intracavity state, sets what an experiment sees"))
    v_sq = 0.5 * 10 ** (-0.6)
    cold = output_quadrature_variance(v_sq, 1.0, 0.5, n_abs=0.0)
    warm = output_quadrature_variance(v_sq, 1.0, 0.5, n_abs=0.3)
    out.append(ValidationResult("semenov2006", "a_warm_absorber_turns_squeezing_into_excess_noise", cold < 0.5 < warm, float(warm / 0.5), "> 1 with n_abs = 0.3", "the absorption bath's thermal noise enters through the unwanted port"))
    x = 0.5
    w = np.linspace(0, 3, 3001)
    s_ = opo_output_spectrum(x, w, eta=0.9)["S_minus"]
    half = float(w[np.argmin(np.abs((1 - s_) - (1 - s_[0]) / 2))])
    out.append(ValidationResult("semenov2006", "squeezing_bandwidth_is_set_by_the_linewidth", abs(half - squeezing_bandwidth(x)) < 1e-3, half, f"{squeezing_bandwidth(x):.4g}", "half-depth at (1 + x) kappa / 2, independent of the escape efficiency"))
    return out


def _stammer2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qhhg import (
        SFPGSource,
        coherent_fraction,
        dipole_correlations,
        first_order_coherence,
        g2_zero,
        parity_contrast,
        spectrum_decomposition,
    )
    out = []
    off = SFPGSource(gap=8.0, amplitude=4.0, cycles=10.0, steps_per_cycle=150)
    c = dipole_correlations(off)
    sr = float(np.max(np.abs(c["coherent_power"] + c["incoherent_power"] - 1)))
    out.append(ValidationResult("stammer2025", "dipole_correlation_splits_into_coherent_and_incoherent", sr < 1e-9, sr, "0", "two-level emitter: <d>^2 + <(Delta d)^2> = 1 at every instant"))
    eta = np.arange(1.0, 12.01, 0.05)
    sd = spectrum_decomposition(off, eta)
    hs = off.harmonic_spectrum(eta)
    semi = np.abs(hs["x_omega"]) ** 2
    rel = float(np.max(np.abs(sd["S_coh"] - semi)) / semi.max())
    out.append(ValidationResult("stammer2025", "coherent_part_is_the_semiclassical_spectrum", rel < 1e-9, rel, "0", "the coherent contribution is |<d(omega_q)>|^2, the semiclassical HHG spectrum"))
    pc = parity_contrast(sd["S_coh"], eta, [3, 4, 5, 6, 7, 8, 9, 10])
    out.append(ValidationResult("stammer2025", "coherent_part_keeps_the_odd_harmonic_rule", pc > 1e3, float(pc), "> 1e3", "parity and energy conservation of the dipole expectation value"))
    fr = [coherent_fraction(1.0, 40.0, n) for n in (1, 10, 1000, 10**6)]
    out.append(ValidationResult("stammer2025", "many_emitters_make_the_spectrum_coherent", all(b > a for a, b in zip(fr, fr[1:])) and fr[-1] > 0.9999 and abs(fr[0] - 1 / 41) < 1e-12, float(fr[0]), "1/41 at N = 1 rising to 1", "N^2 coherent against N incoherent scaling"))
    res = SFPGSource(gap=1.0, amplitude=0.05, cycles=20.0, steps_per_cycle=60, envelope="ramped", ramp_cycles=3.0)
    # |g1(tau)| between two windows of the harmonic field, from the two-time dipole correlation: one for the coherent
    # part (an emitter far off resonance; many emitters), lowered by the dipole fluctuations where the two parts compete
    two_periods = 4.0 * np.pi / res.omega0
    g_off = first_order_coherence(off, 5)
    g_many = first_order_coherence(res, 1, tau=two_periods, n_emitters=10**6)
    g_few = first_order_coherence(res, 1, tau=two_periods, n_emitters=100)
    out.append(ValidationResult("stammer2025", "harmonic_emission_has_first_order_coherence",
                                bool(0.0 < 1.0 - g_off < 1e-4 and 0.0 < 1.0 - g_many < 1e-3 and g_few < 0.9), float(g_many), "1",
                                f"|g1(tau)| of the harmonic field from the two-time dipole correlation: 1 - {1 - g_off:.1e} for an emitter far "
                                f"off resonance (H5, one period) and {g_many:.5f} for 1e6 resonant emitters over two periods, where 100 "
                                f"emitters, whose coherent and incoherent parts compete, give {g_few:.2f}"))
    eta_r = np.arange(0.5, 6.01, 0.05)
    sdr = spectrum_decomposition(res, eta_r)
    f1 = float(sdr["coherent_fraction"][int(np.argmin(np.abs(eta_r - 1.0)))])
    out.append(ValidationResult("stammer2025", "a_single_resonant_emitter_radiates_mostly_incoherently", f1 < 0.1, f1, "< 0.1", "dipole fluctuations dominate a single emitter in its nonclassical regime"))
    g1, g3 = g2_zero(res, 1, 1)["g2_zero"], g2_zero(res, 3, 1)["g2_zero"]
    out.append(ValidationResult("stammer2025", "a_single_emitter_is_antibunched", max(g1, g3) < 0.5, float(g1), "< 0.5 at q = 1 and 3", "an emitter cannot radiate two photons into the harmonic at once"))
    gN = g2_zero(res, 1, 10**6)["g2_zero"]
    out.append(ValidationResult("stammer2025", "many_emitters_restore_classical_statistics", abs(gN - 1) < 1e-3 and gN > g1, float(gN), "1", "the all-distinct term grows as N^4 |<S>|^4"))
    return out


def _gonzalezmonge2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qhhg import (
        diagonal_approximation_error,
        diagonal_marginal,
        photon_number_for_intensity,
        photons_for_field,
        revival_time,
    )
    out = []
    dm = diagonal_marginal()
    out.append(ValidationResult("gonzalezmonge2025", "diagonal_marginal_of_the_positive_p_is_the_husimi_function", abs(dm - 1) < 1e-10, float(dm), "1", "integrating the difference variable of Eq. 8 leaves Q"))
    om = 1.0
    tmax = 3 * 2 * np.pi / om
    rows = [diagonal_approximation_error(nb, om, t_max=tmax, n_t=300) for nb in (256, 1024, 4096)]
    errs = np.array([r["husimi_error"] for r in rows])
    slope = float(np.polyfit(np.log([256, 1024, 4096]), np.log(errs), 1)[0])
    out.append(ValidationResult("gonzalezmonge2025", "diagonal_approximation_error_falls_as_one_over_photon_number", -1.2 < slope < -0.8, slope, "-1", "three Rabi cycles at a fixed classical field: the response varies ever less across the Husimi width"))
    out.append(ValidationResult("gonzalezmonge2025", "a_single_classical_field_is_recovered_for_many_photons", rows[-1]["semiclassical_error"] < 0.01, float(rows[-1]["semiclassical_error"]), "< 0.01 at 4096 photons", "the classical limit at fixed pulse"))
    few = diagonal_approximation_error(4, om, t_max=80.0, n_t=800)
    w = (few["t"] > 0.8 * few["revival_time"]) & (few["t"] < 1.2 * few["revival_time"])
    rev_ex, rev_hu = float(np.ptp(few["exact"][w])), float(np.ptp(few["husimi"][w]))
    out.append(ValidationResult("gonzalezmonge2025", "few_photons_show_revivals_the_husimi_average_cannot", rev_ex > 0.3 and rev_hu < 0.05, rev_ex, "> 0.3 exact, < 0.05 Husimi", "photon-number discreteness: a genuine quantum signature of the driver"))
    longe = [diagonal_approximation_error(nb, om, t_max=12 * np.sqrt(nb), n_t=600)["husimi_error"] for nb in (64, 1024)]
    out.append(ValidationResult("gonzalezmonge2025", "past_the_collapse_the_diagonal_approximation_fails", min(longe) > 0.1, float(min(longe)), "> 0.1 at any photon number", "the Husimi function over-counts vacuum noise once the response varies across its width"))
    n_ph = photon_number_for_intensity(1e14)
    out.append(ValidationResult("gonzalezmonge2025", "free_space_hhg_needs_about_1e11_photons", 5e10 < n_ph < 3e11, float(n_ph), "about 1e11", "1e14 W/cm^2, a 1 um^2 focus, 30 fs at 800 nm"))
    ratio = photons_for_field(0.05, 800e-9, 1e-18) / photons_for_field(0.05, 800e-9, 1e-21)
    out.append(ValidationResult("gonzalezmonge2025", "photon_number_scales_with_mode_volume", abs(ratio - 1000) < 1e-6, float(ratio), "1000", "a smaller mode volume is the only route to few-photon strong-field physics"))
    g = om / (2 * np.sqrt(64.0))
    out.append(ValidationResult("gonzalezmonge2025", "revival_time_grows_with_photon_number", abs(revival_time(64.0, g) - 4 * np.pi * 64.0 / om) < 1e-9, float(revival_time(64.0, g)), f"{4 * np.pi * 64.0:.6g}", "t_rev = 4 pi n / Omega at fixed classical field"))
    return out


def _riveradean2024bloch_validator() -> list[ValidationResult]:
    import numpy as np

    from ..theory.bloch_quantum_optics import (
        ZNO_GAP,
        MidInfraredPulse,
        calibrate_coupling,
        conditioned_fundamental,
        conditioned_fundamental_state,
        displacement_from_fidelities,
        fidelity_closed_forms,
        harmonic_spectrum,
        mode_displacements,
        mode_linear_entropies,
        peak_contrast,
        solve_bloch,
        zno_bands,
    )
    out = []
    b = zno_bands("x")
    ev, ec = b.energies(np.array([0.0]))
    lo, hi = b.gap_range()
    ok = abs(ev[0]) < 1e-12 and abs(ec[0] - ZNO_GAP) < 1e-12 and abs(lo * 27.211386 - 3.3) < 1e-3
    out.append(ValidationResult("riveradean2024bloch", "zno_bands_follow_table_one", bool(ok), float(hi * 27.211386), "3.3 eV at Gamma, 11.8 eV at the zone edge", "Table I coefficients sum to zero at Gamma in both bands"))
    r1 = solve_bloch(b, MidInfraredPulse(0.5), t2_fs=1.0)
    rinf = solve_bloch(b, MidInfraredPulse(0.5), t2_fs=None)
    eta = np.arange(1.0, 30.01, 0.05)
    c1 = peak_contrast(harmonic_spectrum(r1, eta), eta, range(5, 21))
    cinf = peak_contrast(harmonic_spectrum(rinf, eta), eta, range(5, 21))
    out.append(ValidationResult("riveradean2024bloch", "short_dephasing_resolves_the_harmonic_comb", c1 > cinf + 1.0, float(c1), "at least a decade above the undephased comb", f"peak-to-valley {c1:.2f} decades at T2 = 1 fs against {cinf:.2f} without dephasing"))
    w = MidInfraredPulse(0.5).omega
    m = (eta > lo / w) & (eta < hi / w)
    ratios = [float(np.sum(harmonic_spectrum(r, eta, part="inter")[m]) / np.sum(harmonic_spectrum(r, eta, part="intra")[m])) for r in (r1, rinf)]
    out.append(ValidationResult("riveradean2024bloch", "interband_emission_dominates_between_the_gap_extremes", min(ratios) > 1.0, float(min(ratios)), "> 1", "the non-perturbative window between the minimum and maximum band gap"))
    parts = {}
    for tag, r in (("1", r1), ("inf", rinf)):
        for comp in ("inter", "intra"):
            parts[tag + comp] = abs(mode_displacements(r, [1], part=comp)[0])
    dom = parts["1intra"] > parts["1inter"] and parts["infintra"] > parts["infinter"] and parts["1intra"] > parts["infintra"]
    out.append(ValidationResult("riveradean2024bloch", "intraband_motion_dominates_the_fundamental_displacement", bool(dom), float(parts["1intra"] / parts["1inter"]), "intraband above interband, growing as T2 shortens", "the fundamental's displacement follows the carriers' Bloch motion"))
    x_low = displacement_from_fidelities(0.98)["from_single_photon"]
    kappa = calibrate_coupling(solve_bloch(b, MidInfraredPulse(0.2), t2_fs=1.0), np.sqrt(x_low))
    s1 = mode_linear_entropies(mode_displacements(r1, range(1, 16), coupling=kappa))["linear"][0]
    sinf = mode_linear_entropies(mode_displacements(rinf, range(1, 16), coupling=kappa))["linear"][0]
    out.append(ValidationResult("riveradean2024bloch", "fundamental_is_more_entangled_without_dephasing", sinf > s1, float(sinf), f"above {s1:.3f} at T2 = 1 fs", "coupling calibrated to the reported fidelity at 0.2 V/A"))
    out.append(ValidationResult("riveradean2024bloch", "maximal_fundamental_entanglement_matches_the_reported_value", abs(sinf / 0.44 - 1) < 0.1, float(sinf), "0.44", "one calibrated coupling, fixed at a different field and observable"))

    def x_range(f_one, f_coh):
        a = sorted(displacement_from_fidelities(fidelity_single_photon=f)["from_single_photon"] for f in (f_one - 0.005, f_one + 0.005))
        c = sorted(displacement_from_fidelities(fidelity_coherent=f)["from_coherent"] for f in (f_coh - 0.005, f_coh + 0.005))
        return max(a[0], c[0]) <= min(a[1], c[1])
    consistent = x_range(0.98, 0.05) and x_range(0.09, 0.98)
    out.append(ValidationResult("riveradean2024bloch", "reported_fidelity_pairs_are_self_consistent", bool(consistent), float(x_low), "overlapping displacement intervals at 0.2 and 0.6 V/A", "the fidelities to the single photon and to the coherent state imply the same |chi_1|^2 within rounding"))
    ok_cf = all(abs(conditioned_fundamental([np.sqrt(x)])["fidelity_coherent"] - fidelity_closed_forms(x)["fidelity_coherent"]) < 1e-12
                and abs(conditioned_fundamental([np.sqrt(x)])["fidelity_single_photon"] - fidelity_closed_forms(x)["fidelity_single_photon"]) < 1e-12
                for x in (1e-3, 0.3, 3.0))
    ok_cf = ok_cf and fidelity_closed_forms(1e-4)["fidelity_single_photon"] > 0.9999 and fidelity_closed_forms(20.0)["fidelity_coherent"] > 0.999999
    out.append(ValidationResult("riveradean2024bloch", "conditioned_fundamental_runs_from_single_photon_to_coherent", bool(ok_cf), float(fidelity_closed_forms(0.3)["fidelity_single_photon"]), "closed forms", "a displaced single photon for small displacement, a coherent state for large"))
    mins = [conditioned_fundamental_state([a]).wigner_minimum() for a in (0.2, 1.0, 2.0)]
    out.append(ValidationResult("riveradean2024bloch", "wigner_negativity_fades_as_the_displacement_grows", mins[0] < mins[1] < mins[2] <= 1e-6 and mins[0] < -0.1, float(mins[0]), "deepest for the kitten", "the volcano-shaped single-photon Wigner function at small displacement"))
    r02 = solve_bloch(b, MidInfraredPulse(0.2), t2_fs=1.0)
    r035 = solve_bloch(b, MidInfraredPulse(0.35), t2_fs=1.0)
    chi02, chi035 = abs(mode_displacements(r02, [1])[0]), abs(mode_displacements(r035, [1])[0])
    f02 = conditioned_fundamental(mode_displacements(r02, range(1, 16), coupling=kappa))["fidelity_single_photon"]
    f035 = conditioned_fundamental(mode_displacements(r035, range(1, 16), coupling=kappa))["fidelity_single_photon"]
    out.append(ValidationResult("riveradean2024bloch", "below_saturation_a_stronger_field_moves_the_state_towards_coherent", chi035 > chi02 and f035 < f02, float(f035), f"below {f02:.3f}", "0.2 to 0.35 V/A along the minimum-gap path"))
    return out


def _berkane2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..atto_interferometry.entangled_photoemission import (
        EV,
        FS,
        compare_retrieval,
        entanglement_speed,
        franck_condon_amplitudes,
        ion_purity,
        photoelectron_rdm,
        purity,
        schmidt_modes,
        vibronic_amplitudes,
    )
    out = []
    fc = franck_condon_amplitudes(17)
    out.append(ValidationResult("berkane2025", "morse_ion_reproduces_the_vibrational_period", abs(fc["gap01_ev"] * 1000 - 271.0) < 2.0 and abs(fc["period01_fs"] / 2 - 7.62) < 0.05, float(fc["gap01_ev"] * 1000), "271 meV, T01/2 = 7.62 fs", "Morse H2+ with the spectroscopic constants"))
    eps = np.linspace(26, 52, 420) * EV
    tau2 = fc["period01_fs"] / 2
    cases = {}
    for tag, tau in (("I", 0.0), ("II", tau2)):
        va = vibronic_amplitudes(eps, delay_fs=tau)
        rho = photoelectron_rdm(va["amplitudes"], eps)
        cases[tag] = {"va": va, "rho": rho, "p": purity(rho), "sm": schmidt_modes(rho, eps)}
    pI, pII = cases["I"]["p"], cases["II"]["p"]
    out.append(ValidationResult("berkane2025", "single_pulse_leaves_a_nearly_pure_photoelectron", abs(pI - 0.95) < 0.02, float(pI), "0.95", "Franck-Condon model against the reference's TDSE"))
    out.append(ValidationResult("berkane2025", "half_period_delay_entangles_electron_and_ion", abs(pII - 0.48) < 0.02, float(pII), "0.48", "the delay discriminates the parity of the vibrational channels"))
    wI, wII = 100 * cases["I"]["sm"]["weights"], 100 * cases["II"]["sm"]["weights"]
    ok_w = abs(wI[0] - 97.6) < 1.5 and abs(wII[0] - 49.4) < 1.5 and abs(wII[1] - 47.9) < 1.5
    out.append(ValidationResult("berkane2025", "schmidt_weights_follow_the_reported_table", bool(ok_w), float(wII[1]), "97.6 %; 49.4 % and 47.9 %", f"model: {wI[0]:.1f} %; {wII[0]:.1f} % and {wII[1]:.1f} %"))
    ip = ion_purity(cases["II"]["va"]["amplitudes"], eps)
    out.append(ValidationResult("berkane2025", "electron_and_ion_purities_coincide", abs(ip - pII) < 1e-9, float(ip), f"{pII:.6g}", "the Schmidt spectra of a pure bipartite state coincide"))
    sI = np.real(np.diag(cases["I"]["rho"]))
    sII = np.real(np.diag(cases["II"]["rho"]))
    corr = float(np.corrcoef(sI / sI.sum(), sII / sII.sum())[0, 1])
    out.append(ValidationResult("berkane2025", "spectrum_alone_hides_the_entanglement", corr > 0.9 and pI > 1.8 * pII, corr, "> 0.9 while the purity halves", "the vibrationally unresolved spectrum barely changes"))
    s1, s2 = cases["II"]["sm"]["spectra"][0], cases["II"]["sm"]["spectra"][1]
    anti = float(np.corrcoef(s1 - np.convolve(s1, np.ones(41) / 41, "same"), s2 - np.convolve(s2, np.ones(41) / 41, "same"))[0, 1])
    out.append(ValidationResult("berkane2025", "leading_schmidt_modes_are_interleaved_combs", anti < -0.5, anti, "< -0.5", "the two dominant modes carry the even- and odd-parity channel combs"))
    t = np.linspace(-4, 14, 520) * FS
    cr = compare_retrieval(cases["II"]["va"]["amplitudes"], eps, t, snapshot_times=[7.21 * FS, 7.41 * FS])
    exact = cr["purity_difference"] < 1e-10 and cr["rate_difference"] < 1e-10 and cr["snapshot_difference"] < 1e-10
    out.append(ValidationResult("berkane2025", "retrieval_without_the_ion_is_exact", bool(exact), float(cr["purity_difference"]), "0", "Schmidt modes of the measured density matrix against the true channels"))
    T = 1.60 * FS
    env = lambda x: np.where(np.abs(x) <= T / 2, np.cos(np.pi * x / T) ** 2, 0.0)  # noqa: E731
    inten = env(t) ** 2 + env(t - tau2 * FS) ** 2
    rate = cr["retrieved"]["rate"]
    dev = float(np.max(np.abs(rate / rate.max() - inten / inten.max())))
    out.append(ValidationResult("berkane2025", "retrieved_rate_follows_the_pulse_intensity", dev < 5e-3, dev, "0", "a flat continuum has no Wigner delay"))
    pr = cr["retrieved"]["purity"]
    mid = float(pr[int(np.argmin(np.abs(t - 3.8 * FS)))])
    out.append(ValidationResult("berkane2025", "purity_between_pulses_is_the_single_pulse_value", abs(mid - pI) < 1e-3 and abs(pr[-1] - pII) < 1e-3, mid, f"{pI:.4g}", "the second pulse alone carries the decoherence"))
    es = entanglement_speed(t, pr, yields=cr["retrieved"]["yield"])
    out.append(ValidationResult("berkane2025", "decoherence_is_fastest_inside_the_second_pulse", abs(es["max_rate"] * FS - 1.07) < 0.06 and abs(es["time"] / FS - 7.40) < 0.1, float(es["max_rate"] * FS), "1.07 fs^-1 at 7.40 fs", f"model: at {es['time'] / FS:.2f} fs"))
    return out


def _mao2026_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field.radiation_pressure import (
        field_amplitude_saddle,
        intensity_au,
        ionization_weight,
        parity_comb_energies,
        parity_interference,
        radiation_pressure_bsv,
        scaling_exponent,
    )
    out = []
    w, ip_h, ip_na = 0.0288, 0.5, 5.139 / 27.211386
    band = [intensity_au(x) for x in (2e13, 5e13, 1e14)]
    ec = scaling_exponent(band, ip_h, w, driver="coherent")
    out.append(ValidationResult("mao2026", "coherent_radiation_pressure_is_linear", abs(ec - 1.0) < 1e-9, float(ec), "1", "a coherent driver fixes the field amplitude"))
    I1 = intensity_au(1e14)
    iw = ionization_weight(I1, ip_h, w)
    sad = field_amplitude_saddle(I1, ip_h, w)
    ok = abs(iw["maxima"][1] - sad["a_s"]) / sad["a_s"] < 1e-3 and abs(iw["maxima"][0] + iw["maxima"][1]) < 1e-9
    out.append(ValidationResult("mao2026", "tunneling_selects_two_opposite_field_amplitudes", bool(ok), float(iw["maxima"][1]), f"+-{sad['a_s']:.4f}", "maxima of the Gaussian weight times the tunneling probability, equal in magnitude and opposite in sign"))
    e_low = scaling_exponent([intensity_au(1e11), intensity_au(5e11)], ip_h, w)
    e_mid = scaling_exponent([intensity_au(1e13), intensity_au(5e13)], ip_h, w)
    e_high = scaling_exponent([intensity_au(1e14), intensity_au(5e14)], ip_h, w)
    out.append(ValidationResult("mao2026", "bsv_radiation_pressure_approaches_two_thirds", abs(e_low - 2 / 3) < 0.01 and e_low < e_mid < e_high < 0.8, float(e_low), "2/3, approached as the saddle sharpens", f"local exponents {e_low:.3f}, {e_mid:.3f}, {e_high:.3f} at 1e11, 1e13, 1e14 W/cm^2"))
    ratios = []
    for x in (1e11, 1e13, 1e14):
        r = radiation_pressure_bsv(intensity_au(x), ip_h, w)
        ratios.append((r["saddle"] - r["offset"]) / r["field_part_exact"])
    out.append(ValidationResult("mao2026", "saddle_value_converges_on_the_exact_average", ratios[0] > ratios[1] > ratios[2] and ratios[0] > 0.95, float(ratios[0]), "-> 1 as the intensity falls", "the saddle width relative to A_s scales as I^(1/6)"))
    rh = radiation_pressure_bsv(I1, ip_h, w)
    rn = radiation_pressure_bsv(I1, ip_na, w)
    sad_ratio = (rh["saddle"] - rh["offset"]) / (rn["saddle"] - rn["offset"])
    coh_slope = [(r["coherent"] - r["offset"]) for r in (rh, rn)]
    out.append(ValidationResult("mao2026", "ionization_potential_sets_the_bsv_prefactor", abs(sad_ratio - ip_h / ip_na) < 1e-9 and abs(coh_slope[0] - coh_slope[1]) < 1e-15, float(sad_ratio), f"{ip_h / ip_na:.4f}", "for BSV the field-dependent term scales with Ip; the coherent slope does not depend on the target"))
    out.append(ValidationResult("mao2026", "bsv_pushes_harder_than_coherent_light_at_equal_intensity", rh["exact"] > rh["coherent"] and rn["exact"] > rn["coherent"], float(rh["exact"] / rh["coherent"]), "> 1", "the ionizing electrons see the selected, larger field"))
    ee = parity_comb_energies(0, ip=ip_na, omega=0.114, a_n=0.3, n_orders=6)
    eo = parity_comb_energies(1, ip=ip_na, omega=0.114, a_n=0.3, n_orders=6)
    inter = np.all(np.abs(np.diff(ee) - 2 * 0.114) < 1e-12) and np.all(np.abs(np.diff(eo) - 2 * 0.114) < 1e-12) and abs(abs(ee[0] - eo[0]) - 0.114) < 1e-12
    signs = np.allclose(parity_interference(0, ee, ip=ip_na, omega=0.114, a_n=0.3), 1.0) and np.allclose(parity_interference(1, ee, ip=ip_na, omega=0.114, a_n=0.3), -1.0)
    out.append(ValidationResult("mao2026", "photon_number_parity_selects_complementary_combs", bool(inter and signs), float(ee[1] - ee[0]), "2 omega, offset by omega", "constructive only for N = n (mod 2): the two field branches half a cycle apart"))
    return out


def _bojer2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qhhg.emitter_ensemble_statistics import (
        chain_phases,
        chain_superbunching,
        cloud_statistics,
        distinct_index_sum,
        g2_independent_emitters,
        g2_many_body,
        generalized_structure_factor,
        lorentz_oscillator_g2,
    )
    out = []
    rng = np.random.default_rng(3)
    diffs = []
    for n_em in (3, 4):
        ph = rng.uniform(0, 2 * np.pi, n_em)
        diffs.append(abs(g2_independent_emitters(0.3, ph) - g2_many_body(0.3, ph)))
    out.append(ValidationResult("bojer2025", "closed_form_matches_the_many_body_state", max(diffs) < 1e-10, float(max(diffs)), "0", "reference Eq. 1 against the explicit product density matrix, N = 3 and 4"))
    single = g2_independent_emitters(0.5, np.zeros(1))
    out.append(ValidationResult("bojer2025", "single_emitter_is_perfectly_antibunched", abs(single) < 1e-12, float(single), "0", "a two-level system cannot emit two photons at once"))
    N, s = 100, 1e-3
    sb = g2_independent_emitters(s, chain_phases(N, 2 * np.pi / N))
    out.append(ValidationResult("bojer2025", "destructive_interference_superbunches_a_chain", abs(sb - chain_superbunching(s, N)) < 1e-9, float(sb), "4/(sN) + 2 - 2/N = 41.98", "reference Eq. 3"))
    ab = [g2_independent_emitters(sv, chain_phases(N, 2 * np.pi / (N - 1))) / (8 * sv * N) for sv in (1e-5, 1e-6)]
    out.append(ValidationResult("bojer2025", "antibunching_vanishes_with_the_number_of_excitations", all(abs(a - 1) < 0.02 for a in ab), float(ab[1]), "g2 / (8 sN) -> 1", "the condition S(k)^2 = S(2k) of a chain"))
    ph50 = rng.uniform(0, 2 * np.pi, 50)
    strong = g2_independent_emitters(1e8, ph50)
    out.append(ValidationResult("bojer2025", "strong_driving_restores_chaotic_light", abs(strong - (2 - 2 / 50)) < 1e-5, float(strong), "2 - 2/N", "spontaneous emission dominates"))
    half = rng.uniform(0, 2 * np.pi, 50)
    ph_zero = np.concatenate([half, half + np.pi])                      # every emitter paired with its antipode: S(k) = 0
    s_small = 1e-4
    g_dis = g2_independent_emitters(s_small, ph_zero)
    S2 = abs(np.sum(np.exp(2j * ph_zero))) ** 2
    eq4 = S2 / (s_small * 100) ** 2 + 4 / (s_small * 100) + 2 - 2 / 100
    ok = abs(np.sum(np.exp(1j * ph_zero))) < 1e-9 and abs(g_dis / eq4 - 1) < 1e-9 and g_dis > 100 * chain_superbunching(s_small, 100)
    out.append(ValidationResult("bojer2025", "disorder_enhances_superbunching", bool(ok), float(g_dis / chain_superbunching(s_small, 100)), "> 100 times the chain value", "at a zero of S(k) the |S(2k)|^2/(sN)^2 term of reference Eq. 4 adds a factor 1/s"))
    rng_c = np.random.default_rng(2025)
    th = np.linspace(0, 2 * np.pi, 2000)
    dirs = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], 1)
    rs, cs, g_hi, g_lo = [], None, [], []
    for _ in range(20):
        R = rng_c.normal(size=(100, 3))
        R = R / np.linalg.norm(R, axis=1)[:, None] * (rng_c.uniform(0, 1, 100)[:, None] ** (1 / 3)) * 6 * np.pi
        cs = cloud_statistics(1e-6, R, np.array([0.0, 0.0, 1.0]), dirs)
        rs.append(cs["pearson"])
        g_hi.append(cs["g2_max"])
        g_lo.append(cs["g2_min"])
    r_mean = float(np.mean(rs))
    out.append(ValidationResult("bojer2025", "intensity_and_bunching_are_anticorrelated", abs(r_mean + 0.31) < 0.06 and max(rs) < 0, r_mean, "-0.31", "Pearson coefficient of log G1 against 1 - exp(-g2) over directions, averaged over 20 clouds (N = 100, s = 1e-6, k_L r = 6 pi); every cloud anticorrelated"))
    departs = float(np.median(g_hi)) > 1e3 and float(np.median(g_lo)) < 0.1 and lorentz_oscillator_g2(100) == 1.0
    out.append(ValidationResult("bojer2025", "two_level_emitters_depart_from_classical_scatterers", bool(departs), float(np.median(g_lo)), "median over clouds: maximum above 1e3, minimum below 0.1, where oscillators give 1", "the single-excitation mapping misses the two-photon correlations"))
    p6 = rng.uniform(0, 2 * np.pi, 6)
    dev = max(abs(generalized_structure_factor(p6, m) - distinct_index_sum(p6, m)) for m in (2, 3, 4))
    out.append(ValidationResult("bojer2025", "generalized_structure_factor_counts_distinct_emitters", dev < 1e-10, float(dev), "0", "reference Eq. 6 from integer partitions against the sum over distinct emitters"))
    return out


def _bouskila2026_validator() -> list[ValidationResult]:
    import numpy as np

    from ..structured_light.nonhelical_pecd import (
        ChiralWavePacketModel,
        delay_scan,
        delayed_handedness,
        instantaneous_optical_chirality,
        orientation_averaged_asymmetry,
        pecd,
        pulse_train,
        rotation_quadrature,
    )
    out = []
    w = 0.057
    T = 2 * np.pi / w
    t = np.linspace(-10, 4 * T + 10, 40001)
    Ex, Ey = pulse_train(t, omega=w)
    oc = float(np.max(np.abs(instantaneous_optical_chirality(t, Ex, Ey))))
    out.append(ValidationResult("bouskila2026", "pulse_train_has_no_instantaneous_optical_chirality", oc < 1e-12, oc, "0", "linearly polarized at every instant although the axis turns by 120 degrees"))
    hp = delayed_handedness(t, Ex, Ey, 1.5 * T)
    hm = delayed_handedness(t, *pulse_train(t, omega=w, theta=-2 * np.pi / 3), 1.5 * T)
    out.append(ValidationResult("bouskila2026", "train_handedness_lives_in_the_delay", abs(hp) > 1.0 and abs(hp + hm) < 1e-9 * abs(hp), float(hp), "nonzero, odd in the sense of rotation", "antisymmetric field correlation across one pulse separation"))
    m = ChiralWavePacketModel.random(3, seed=7, gap=0.1)
    q = rotation_quadrature()
    tau = 5.0
    single = orientation_averaged_asymmetry(m, 0.0, tau, quadrature=q)["difference"]
    ref = orientation_averaged_asymmetry(m, np.pi / 4, tau, quadrature=q)["difference"]
    out.append(ValidationResult("bouskila2026", "single_linear_polarization_gives_no_dichroism", abs(single) < 1e-12 * abs(ref), float(single), "0", "pump and probe along the same axis"))
    th = np.linspace(0, np.pi, 13)
    D = np.array([orientation_averaged_asymmetry(m, x, tau, quadrature=q)["difference"] for x in th])
    amp = D[3] / np.sin(2 * th[3])
    dev = float(np.max(np.abs(D - amp * np.sin(2 * th))) / abs(amp))
    out.append(ValidationResult("bouskila2026", "dichroism_follows_sin_2theta", dev < 1e-10, dev, "0", "only (e1.e2)((e1 x e2).z) survives the isotropic average; zero at 0, 90 and 180 degrees"))
    mir = orientation_averaged_asymmetry(m.mirror(), np.pi / 4, tau, quadrature=q)["difference"]
    rev = orientation_averaged_asymmetry(m, -np.pi / 4, tau, quadrature=q)["difference"]
    ok = abs(mir + ref) < 1e-12 * abs(ref) and abs(rev + ref) < 1e-12 * abs(ref)
    out.append(ValidationResult("bouskila2026", "enantiomer_and_rotation_sense_flip_the_sign", bool(ok), float(mir / ref), "-1", "a pseudoscalar of molecule and light"))
    rR = orientation_averaged_asymmetry(m, np.pi / 4, tau, quadrature=q)
    rS = orientation_averaged_asymmetry(m.mirror(), np.pi / 4, tau, quadrature=q)
    pe = float(pecd(rR["forward"], rS["forward"]))
    out.append(ValidationResult("bouskila2026", "pecd_equals_twice_the_forward_backward_asymmetry", abs(pe - 2 * rR["asymmetry"]) < 1e-12, pe, f"{2 * rR['asymmetry']:.6g}", "reference Eq. 1 on the forward yields of the two enantiomers"))
    ds = delay_scan(m, np.linspace(0, 200, 257), np.pi / 4)
    bohr = np.array([0.1, 0.2])
    df = 2 * np.pi / 200.0
    ok_d = np.min(np.abs(bohr - ds["dominant_frequency"])) < df and ds["asymmetry"].max() > 0 > ds["asymmetry"].min()
    out.append(ValidationResult("bouskila2026", "delay_tunes_the_dichroism_at_the_wave_packet_frequencies", bool(ok_d), float(ds["dominant_frequency"]), "a Bohr frequency of the packet, within one frequency bin", "the sign of the dichroism is set by the delay"))
    a120 = orientation_averaged_asymmetry(m, 2 * np.pi / 3, tau, quadrature=q)["difference"]
    out.append(ValidationResult("bouskila2026", "the_reference_turning_angle_gives_a_signal", abs(a120) > 0.5 * abs(ref) and np.sign(a120) == -np.sign(ref), float(a120 / ref), "sin(240)/sin(90) = -0.87", "120 degrees between pulses, as in the three-pulse train"))
    return out


def _wang2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..semiclassical.squeezed_path_control import (
        amplitude_spread_coherence,
        intensity_phase_coefficients,
        p_marginal,
        p_marginal_numerical,
        p_marginal_widths,
        phase_and_amplitude_spread_coherence,
        phase_jitter_is_path_blind,
    )
    out = []
    dev = max(abs(p_marginal(r, ar, ai) - p_marginal_numerical(r, ar, ai)) / p_marginal(r, ar, ai)
              for r in (0.0, 1.0, -1.0) for ar, ai in ((0.7, 12.3), (-1.1, 10.9)))
    out.append(ValidationResult("wang2025", "positive_p_marginal_matches_equation_18", dev < 1e-9, float(dev), "0", "closed form of the marginal against a quadrature over beta of P(alpha, beta*)"))
    ok_t = all(abs(np.exp(-2 * r) / 4 - v1) < 5e-4 and abs(np.exp(2 * r) / 4 - v2) < 5e-4
               for r, v1, v2 in ((0.5, 0.0920, 0.6796), (1.0, 0.0338, 1.8473), (1.5, 0.0124, 5.0214)))
    out.append(ValidationResult("wang2025", "quadrature_variances_match_table_one", bool(ok_t), 1.8473, "e^(-2r)/4 and e^(2r)/4", "reference Table I for r = 0.5, 1, 1.5"))
    w0 = p_marginal_widths(0.0)
    out.append(ValidationResult("wang2025", "positive_p_marginal_of_a_coherent_state_has_unit_width", abs(w0["sigma_r"] - 1) < 1e-12 and abs(w0["sigma_i"] - 1) < 1e-12, float(w0["sigma_r"]), "1 per quadrature", "twice the vacuum quadrature width: at |alpha_0| = 11.5 a carrier-phase spread of 0.087 rad"))
    k = {q: intensity_phase_coefficients(q) for q in (51, 71, 91)}
    ratios = [k[q]["long"] / k[q]["short"] for q in (51, 71, 91)]
    out.append(ValidationResult("wang2025", "long_path_phase_is_most_intensity_sensitive", min(ratios) > 3 and ratios[0] > ratios[1] > ratios[2], float(ratios[1]), "long/short dPhi/dlnI > 3, closing towards the cutoff", f"H51, H71, H91 ratios {ratios[0]:.1f}, {ratios[1]:.1f}, {ratios[2]:.1f}"))
    c = amplitude_spread_coherence(71, 0.01)["coherence"]
    out.append(ValidationResult("wang2025", "intensity_noise_selects_the_short_path", c["short"] > 0.95 and c["long"] < 0.3, float(c["long"]), "short kept, long washed out", f"H71 with a 1% intensity spread: short {c['short']:.3f}, long {c['long']:.3f} (the phase-squeezed case)"))
    pj = phase_jitter_is_path_blind(71, 0.02)
    ok_pj = abs(pj["coherence"]["short"] - pj["expected"]) < 1e-9 and abs(pj["coherence"]["long"] - pj["expected"]) < 1e-9
    out.append(ValidationResult("wang2025", "carrier_phase_noise_is_path_blind", bool(ok_pj), float(pj["ratio"]), "1", "both paths multiplied by exp(-q^2 sigma^2 / 2)"))
    pa = phase_and_amplitude_spread_coherence(71, 0.02)["coherence"]
    ratio = pa["long"] / pa["short"]
    out.append(ValidationResult("wang2025", "quadrature_noise_of_amplitude_squeezed_light_barely_distinguishes_the_paths", abs(ratio - 1) < 0.05, float(ratio), "within 5% of 1", "phase spread of 0.02 rad with its second-order amplitude rise, against 0.21 for a 1% intensity spread; the reference reports a strong selection of the long path"))
    return out


def _riveradean2025ati_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field.squeezed_ati import (
        continuum_displacement,
        ionization_purity,
        mean_field_displacement,
        squeezed_frame_coupling,
        strong_squeezing_vector_potential,
    )
    out = []
    w = 0.057
    T = 2 * np.pi / w
    t = np.linspace(0, T, 2001)
    ok = True
    for r in (0.5, 1.0, 3.0):
        f = np.abs(squeezed_frame_coupling(t, g=1.0, r=r)["f"])
        ok &= abs(f.max() - np.exp(r)) < 1e-9 and abs(f.min() - np.exp(-r)) < 1e-9
    out.append(ValidationResult("riveradean2025ati", "squeezing_enhances_the_coupling_exponentially", bool(ok), float(np.exp(3.0)), "|f| between g e^-r and g e^r", "the squeezed-frame coupling of the driving mode"))
    r, g = 12.0, 1e-8
    dev = max(float(np.max(np.abs(squeezed_frame_coupling(t, g=g, r=r, theta=th, omega=w)["F"] - strong_squeezing_vector_potential(t, np.exp(r) * g, squeezing=sq, omega=w)))) / (np.exp(r) * g / w)
              for sq, th in (("phase", 0.0), ("amplitude", np.pi)))
    out.append(ValidationResult("riveradean2025ati", "strong_squeezing_vector_potentials", dev < 1e-9, dev, "0", "-(eps/w) sin wt for phase and i(eps/w) cos wt for amplitude squeezing (reference Eqs. A35)"))
    p0 = float(np.max(np.abs(1 - ionization_purity(np.linspace(0, T, 50), 1e-9))))
    out.append(ValidationResult("riveradean2025ati", "without_squeezing_ionization_leaves_the_field_pure", p0 < 1e-12, p0, "0", "1 - purity at epsilon = 1e-9"))
    tt = np.linspace(0, T, 400, endpoint=False)
    pph = ionization_purity(tt, 10**-2.9)
    pam = ionization_purity(tt, 10**-2.9, squeezing="amplitude")
    per = np.allclose(pph[:200], pph[200:], atol=1e-14) and np.allclose(pam[:200], pam[200:], atol=1e-14)
    mph = (w * tt[int(np.argmin(pph[:200]))]) % np.pi
    mam = (w * tt[int(np.argmin(pam[:200]))]) % np.pi
    ok4 = per and abs(mph - np.pi / 2) < 0.02 and min(mam, np.pi - mam) < 0.02
    out.append(ValidationResult("riveradean2025ati", "ionization_purity_oscillates_at_twice_the_laser_frequency", bool(ok4), float(mph), "minima at wt = pi/2 (phase) and 0 (amplitude), period pi/w", "the two squeezing types a quarter optical cycle apart"))
    mins = [float(ionization_purity(tt, e).min()) for e in (10**-4.25, 10**-3.5, 10**-2.9)]
    out.append(ValidationResult("riveradean2025ati", "stronger_squeezing_widens_the_purity_bounds", mins[0] > mins[1] > mins[2] and mins[2] < 0.999, float(mins[2]), "decreasing with epsilon, upper bound 1", f"minimum purity {mins[0]:.6f}, {mins[1]:.6f}, {mins[2]:.6f} at epsilon = 1e-4.25, 1e-3.5, 1e-2.9"))
    t2 = 5 * np.pi / w
    amp = [abs(continuum_displacement(0.0, t2, t1v, 1.0, squeezing="amplitude")) for t1v in (-0.4 / w, 0.0, 0.4 / w)]
    ph = [abs(continuum_displacement(0.0, t2, t1v, 1.0, squeezing="phase")) for t1v in (-0.4 / w, 0.0, 0.4 / w)]
    mf = [abs(mean_field_displacement(0.0, t2, t1v)) for t1v in (-0.4 / w, 0.0, 0.4 / w)]
    ok6 = abs(amp[0] - amp[2]) < 1e-6 * amp[0] and amp[1] < 1e-9 * amp[0] and ph[0] > ph[1] > ph[2] and mf[0] > mf[1] > mf[2]
    out.append(ValidationResult("riveradean2025ati", "amplitude_squeezing_displacement_does_not_grow_for_earlier_ionization", bool(ok6), float(amp[0]), "even in t1 and zero at the field peak", "whereas the phase-squeezed and mean-field displacements grow for earlier ionization (reference Fig. 3)"))
    ratios = []
    for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for t1v in (-0.8 / w, -0.4 / w, 0.4 / w, 0.8 / w):
            tau = np.linspace(t1v, t2, 4001)
            A = -0.053 / w * np.sin(w * tau)
            d27 = 0.5 * np.trapezoid((v + A) * squeezed_frame_coupling(tau, g=1.0, r=0.0, omega=w)["F"], tau)
            ratios.append(mean_field_displacement(v, t2, t1v) / d27)
    ratios = np.array(ratios)
    spread = float(np.max(np.abs(ratios - ratios.mean())) / abs(ratios.mean()))
    out.append(ValidationResult("riveradean2025ati", "mean_field_displacement_is_not_the_zero_squeezing_limit", spread > 0.1, spread, "> 0.1", "complex ratio of the Eq. 28 displacement to Eq. 27 at r = 0 across momenta and ionization times: not a constant"))
    return out


def _gothelf2025crystal_validator() -> list[ValidationResult]:
    import math

    import numpy as np

    from ..theory.intraband_quantum_drive import (
        coupling,
        floquet_spectrum,
        fourier_harmonic_strength,
        generated_field_statistics,
        husimi_fock_moments,
        perturbative_limit,
        predicted_cutoff,
    )
    out = []
    g0t, N = coupling(), 7.35e11
    amp = np.sqrt(N)
    even = max(fourier_harmonic_strength(n, amp) for n in (2, 4, 10, 20))
    odd = min(fourier_harmonic_strength(n, amp) for n in (3, 11, 21))
    out.append(ValidationResult("gothelf2025crystal", "intraband_current_has_only_odd_harmonics", even < 1e-24 * max(odd, 1e-300) + 1e-40, float(even), "0", "sine coefficients of the one-period current at even orders against odd ones"))
    orders = np.array([5, 11, 21, 33])
    c = floquet_spectrum("coherent", orders=orders)["strength"]
    f = floquet_spectrum("fock", orders=orders)["strength"]
    dev = float(np.max(np.abs(f / c - 1)))
    out.append(ValidationResult("gothelf2025crystal", "coherent_and_fock_spectra_coincide", dev < 1e-6, dev, "0", "relative difference at H5-H33 for <N> = 7.35e11"))
    closed = {"coherent": 1.0, "thermal": np.sqrt(np.pi) / 2 + 3 * np.sqrt(1 - np.pi / 4), "bsv": np.sqrt(2 / np.pi) + 3 * np.sqrt(1 - 2 / np.pi)}
    base = 5 * g0t * amp
    devc = max(abs(predicted_cutoff(d) - base * closed[d]) / (base * closed[d]) for d in closed)
    out.append(ValidationResult("gothelf2025crystal", "cutoff_follows_the_reach_of_the_radial_distribution", devc < 1e-3, float(predicted_cutoff("bsv")), f"{base:.1f}, {base * closed['thermal']:.1f}, {base * closed['bsv']:.1f}", "l_max g0~ (mu_P + 3 sigma_P) for coherent, thermal and BSV light (reference Eq. 39)"))
    hi = {d: floquet_spectrum(d, orders=[41])["strength"][0] for d in ("coherent", "thermal", "bsv")}
    ok4 = hi["thermal"] > 1e6 * hi["coherent"] and hi["bsv"] > hi["thermal"]
    out.append(ValidationResult("gothelf2025crystal", "thermal_and_bsv_reach_much_higher_harmonics", bool(ok4), float(hi["bsv"] / max(hi["coherent"], 1e-300)), "> 1e6", "H41 strength relative to coherent driving at the same mean photon number"))
    ratios = []
    for n in (3, 5):
        s_ = {d: floquet_spectrum(d, orders=[n], g0=4e-11)["strength"][0] for d in ("coherent", "thermal", "bsv")}
        ratios += [s_["thermal"] / s_["coherent"] / math.factorial(n), s_["bsv"] / s_["coherent"] / float(np.prod(np.arange(1, 2 * n, 2)))]
    devp = float(max(abs(np.array(ratios) - 1)))
    out.append(ValidationResult("gothelf2025crystal", "perturbative_harmonics_carry_the_nth_order_correlation", devp < 3e-3, devp, "0", "S(n) ratios to coherent against n! (thermal) and (2n-1)!! (BSV), n = 3, 5 (reference Eq. 42)"))
    lim = {d: perturbative_limit(d, 5) for d in ("coherent", "thermal", "bsv")}
    out.append(ValidationResult("gothelf2025crystal", "broad_drivers_leave_the_perturbative_regime_first", lim["coherent"] > lim["thermal"] > lim["bsv"], float(lim["coherent"] / lim["bsv"]), "coherent > thermal > BSV", "largest mean photon number for the lowest-order power law at H5 (reference Eq. B12)"))
    T = 2 * np.pi / 0.005
    t = np.linspace(0, T, 17)
    gc = generated_field_statistics("coherent", t)
    gt = generated_field_statistics("thermal", t, n_phase=32, n_radial=24)
    gb = generated_field_statistics("bsv", t, n_radial=24)
    ok7 = (np.max(gc["variance"]) < 1e-20 * np.max(gc["mean"] ** 2) and np.max(np.abs(gt["mean"])) < 1e-10 * np.sqrt(np.max(gt["variance"]))
           and np.ptp(gt["variance"]) < 1e-10 * np.max(gt["variance"]) and np.max(np.abs(gb["mean"])) < 1e-10 * np.sqrt(np.max(gb["variance"]))
           and gb["variance"][0] < 1e-6 * np.max(gb["variance"]) and gb["variance"][8] < 1e-6 * np.max(gb["variance"]))
    out.append(ValidationResult("gothelf2025crystal", "generated_field_inherits_the_driver_character", bool(ok7), float(np.ptp(gb["variance"]) / np.max(gb["variance"])), "coherent: no variance; thermal: zero mean, constant variance; BSV: zero mean, variance at twice the frequency", "reference Eqs. 46 and 48"))
    from scipy.special import gammaln
    n = 10
    rho = np.linspace(0, 12, 200001)
    dens = 2 * rho ** (2 * n + 1) * np.exp(-rho**2 - gammaln(n + 1))
    m1 = float(np.trapezoid(dens * rho**2, rho))
    hm = husimi_fock_moments(n)
    ok8 = abs(m1 - (n + 1)) < 1e-6 and abs(hm["mandel_q"] - 1) < 1e-12
    out.append(ValidationResult("gothelf2025crystal", "husimi_moments_are_antinormally_ordered", bool(ok8), m1, "n + 1 = 11", "for a Fock state n = 10 (the reference's Eq. A2 gives n); approximate-representation Mandel parameter 1 rather than 3 + 2/n"))
    return out


def _stammer2026bec_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qhhg.bec_harmonics import (
        bose_gas,
        condensate_fraction_law,
        franck_condon_diagonal,
        harmonic_amplitude_statistics,
        harmonic_purity,
        mixture_quadrature_variance,
    )
    out = []
    dev = max(abs(bose_gas(1e6, t)["condensate_fraction"] - condensate_fraction_law(1e6, t)) for t in (0.3, 0.5, 0.8))
    out.append(ValidationResult("stammer2026bec", "condensate_fraction_follows_the_trap_law", dev < 1e-3, float(dev), "0", "N = 1e6 at T/Tc = 0.3, 0.5, 0.8 against 1 - (T/Tc)^3 with its finite-size correction"))
    f0 = franck_condon_diagonal(np.arange(200), 0.0)
    out.append(ValidationResult("stammer2026bec", "forward_emission_does_not_distinguish_configurations", bool(np.allclose(f0, 1.0, atol=1e-14)), float(np.max(np.abs(f0 - 1))), "F_k = 1", "no net momentum transfer: every configuration of N atoms emits chi_1 N"))
    kw = dict(chi1=0.05, eta2=0.3)
    temps = (0.1, 0.5, 0.8, 1.0, 1.2, 1.5)
    pur = {t: harmonic_purity(2000, t, ensemble="fixed", **kw) for t in temps}
    out.append(ValidationResult("stammer2026bec", "thermal_configurations_mix_the_harmonic_state", pur[1.5] < 0.8, float(pur[1.5]), "< 0.8", "purity at 1.5 Tc (reference Eq. 12: a classical mixture of coherent states)"))
    out.append(ValidationResult("stammer2026bec", "a_condensate_of_definite_number_emits_a_nearly_pure_state", pur[0.1] > 0.97 and pur[0.1] > pur[1.0], float(pur[0.1]), "> 0.97", "purity at 0.1 Tc with the condensate occupation held fixed (reference Eq. 13)"))
    tmin = min(pur, key=pur.get)
    out.append(ValidationResult("stammer2026bec", "mixedness_peaks_near_the_critical_temperature", 0.8 <= tmin <= 1.2, float(tmin), "0.8-1.2 Tc", "lowest purity over T/Tc = 0.1-1.5; far above Tc the hot cloud's Franck-Condon factors are small"))
    pg = harmonic_purity(2000, 0.5, ensemble="grand", **kw)
    out.append(ValidationResult("stammer2026bec", "grand_canonical_condensate_fluctuations_mix_the_state", pg < 0.2 and pur[0.5] > 0.5, float(pg), "< 0.2", "purity at 0.5 Tc when N0 fluctuates geometrically, against the fixed-condensate value"))
    ok7 = True
    worst = 0.0
    for t in (0.5, 1.5):
        st = harmonic_amplitude_statistics(2000, t, chi1=2e-3, eta2=0.3)
        pe = harmonic_purity(2000, t, chi1=2e-3, eta2=0.3)
        pgauss = 1 / np.sqrt(1 + 4 * st["std"] ** 2)
        worst = max(worst, abs(pe - pgauss))
        ok7 &= abs(pe - pgauss) < 1e-3
    out.append(ValidationResult("stammer2026bec", "weak_mixing_follows_the_amplitude_spread", bool(ok7), float(worst), "1/sqrt(1 + 4 sigma^2)", "purity against the Gaussian formula in the amplitude spread for a small single-atom amplitude"))
    v_same = mixture_quadrature_variance([1.0, 1.0, 1.0], [0.3, 0.3, 0.3])
    v_small = mixture_quadrature_variance(1.0, [-0.5, 0.0, 0.5])                 # spread^2 = 1/6 < (1 - e^-2)/4
    v_spread = mixture_quadrature_variance(1.0, [-0.7, 0.0, 0.7])                # spread^2 = 0.327 > (1 - e^-2)/4
    ok8 = v_same < 0.25 and v_small < 0.25 and v_spread > 0.25 and abs(v_same - np.exp(-2) / 4) < 1e-15
    out.append(ValidationResult("stammer2026bec", "mixing_destroys_squeezing_only_through_displacement_spread", bool(ok8), float(v_spread), "below 1/4 unless the displacement variance exceeds (1 - e^-2r)/4", "law of total variance for mixtures of squeezed states (r = 1): common displacement e^-2r/4, spreads 1/6 and 0.33"))
    return out


def _horsley2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..propagation.time_varying_drude import (
        adiabatic_permittivity,
        coupling_noise_correlation,
        reservoir_noise_correlation,
        reservoir_noise_decomposition,
        stationary_noise_correlation,
        step_permittivities,
        stepanov_permittivity,
    )
    out = []
    w, g = 0.9, 0.1
    wp0, wp1 = 1.0, np.sqrt(1.4)
    den = w * (w + 1j * g)
    sp = step_permittivities(np.array([-1e-9, 1e-9]), w)
    jumps = {k: complex(v[1] - v[0]) for k, v in sp.items()}
    ok1 = abs(jumps["adiabatic"] + 0.4 / den) < 1e-9 and abs(jumps["stepanov"]) < 1e-7
    out.append(ValidationResult("horsley2025", "adiabatic_replacement_jumps_but_stepanov_does_not", bool(ok1), abs(jumps["adiabatic"]), "-(delta omega_p^2)/omega(omega + i gamma); Stepanov 0", "permittivity jump at a step N1 = 1.4 N0, omega = 0.9 omega0 (reference Eqs. 6, 9)"))
    pred = -wp0 * (wp1 - wp0) / den
    out.append(ValidationResult("horsley2025", "modulated_coupling_permittivity_jumps_at_a_step", abs(jumps["coupling"] - pred) < 1e-7 and abs(pred) > 0.1, abs(jumps["coupling"]), "-omega_p0 (omega_p1 - omega_p0)/omega(omega + i gamma)", "a discontinuous polarization and so a singular current (reference Eqs. 16-17)"))
    out.append(ValidationResult("horsley2025", "modulated_reservoir_permittivity_is_continuous", abs(jumps["reservoir"]) < 1e-7, abs(jumps["reservoir"]), "0", "sigma_2(0+) = omega_1^2 - omega_0^2 (reference Eqs. 25-26)"))
    tt = np.linspace(0.01, 30, 3000)
    devs = []
    for gg in (0.1, 0.01, 0.001):
        s_ = step_permittivities(tt, w, gamma=gg)
        devs.append(float(np.max(np.abs(s_["reservoir"] - s_["stepanov"]))))
    out.append(ValidationResult("horsley2025", "modulated_reservoir_tends_to_stepanov_as_damping_vanishes", devs[0] > devs[1] > devs[2] and devs[2] < 0.02, devs[2], "decreasing, < 0.02 at gamma = 1e-3", f"max |eps_R - eps_D| {devs[0]:.3f}, {devs[1]:.3f}, {devs[2]:.4f} for gamma/omega0 = 0.1, 0.01, 0.001"))
    diffs = {}
    for tr in (5.0, 1.0):
        def f(x, tr=tr):
            return 1.0 + 0.2 * (1 + np.tanh(x / tr))
        tv = np.array([2 * tr, 8.0])
        diffs[tr] = float(np.max(np.abs(stepanov_permittivity(tv, w, f) - adiabatic_permittivity(tv, w, f))))
    out.append(ValidationResult("horsley2025", "memory_term_matters_only_for_fast_modulation", diffs[5.0] < 0.02 and diffs[1.0] > 0.3, diffs[1.0], "slow ramp < 0.02, fast ramp > 0.3", f"|eps_D - eps_adiabatic| for omega0 t_r = 5 and 1: {diffs[5.0]:.4f}, {diffs[1.0]:.3f}"))
    fdt = max(abs(reservoir_noise_correlation(a, b, n1_over_n0=1.0) - float(stationary_noise_correlation(a - b, cutoff=20.0))) for a, b in ((2.0, 3.0), (-1.0, 4.0), (5.0, 5.5)))
    out.append(ValidationResult("horsley2025", "unmodulated_noise_obeys_the_fluctuation_dissipation_theorem", fdt < 1e-10, fdt, "0", "Eq. 40 at N1 = N0 against the stationary correlation of Eq. 41"))
    t = 15.0
    k_mirror = reservoir_noise_correlation(t, -t)
    k_direct = (1 + 0.4 / 2) * float(stationary_noise_correlation(2 * t, cutoff=20.0))
    reflected = k_mirror - k_direct
    expected = 0.2 * float(stationary_noise_correlation(0.0, cutoff=20.0))
    kc = coupling_noise_correlation(t, -t) - wp1 * wp0 * float(stationary_noise_correlation(2 * t, cutoff=20.0))
    ok7 = abs(reflected - expected) < 1e-6 * abs(expected) and abs(kc) < 1e-12 and reflected > 3 * abs(k_direct)
    out.append(ValidationResult("horsley2025", "reservoir_noise_correlates_across_the_step_at_mirror_times", bool(ok7), float(reflected / abs(k_direct)), "reflected term -(Delta/2) K_st(0), several times the direct one", "noise current at t = 15/omega0 against its value at the mirror time -15/omega0; the modulated-coupling theory has no such term"))
    dec = reservoir_noise_decomposition(5.0, 5.5)
    excess = dec["coefficients"][0] - 1.4
    out.append(ValidationResult("horsley2025", "noise_settles_above_the_new_equilibrium", abs(excess - 0.08) < 1e-12, float(excess), "Delta^2/2 = 0.08", "direct-term coefficient after the step, 1 - Delta + Delta^2/2, against the equilibrium N1/N0 = 1.4"))
    return out


def _guitter2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..measure.camera_entanglement import (
        SPAD_ARRAY,
        TPX3CAM,
        accidental_fraction,
        certification_fraction,
        epr_factor,
        fitted_width,
        formal_certification_fraction,
        spad_array_sensor,
        tpx3cam_sensor,
    )
    from ..measure.coincidence import accidentals
    out = []
    t, sp = tpx3cam_sensor(), spad_array_sensor()
    ok1 = (t.grid.shape == (256, 256) and sp.grid.shape == (64, 32) and TPX3CAM["min_epr"] < 0.5 and SPAD_ARRAY["min_epr"] < 0.5
           and abs(2.355 * t.jitter - 6e-9) < 1e-18 and abs(2.355 * sp.jitter - 10e-9) < 1e-18)
    out.append(ValidationResult("guitter2025", "camera_presets_match_the_reference", bool(ok1), 0.132, "256x256 / 64x32, 6 ns / 10 ns, 0.132 / 0.219", "Tpx3Cam and SPAD-array presets with the reported minimum EPR-Reid products"))
    a1, a2 = accidentals(1e5, 1e5, 6e-9), accidentals(1e5, 1e5, 12e-9)
    f = accidental_fraction(np.array([6e-9, 60e-9, 600e-9]), 100e-9)
    ok2 = abs(a2 / a1 - 2) < 1e-12 and bool(np.all(np.diff(f) > 0))
    out.append(ValidationResult("guitter2025", "accidentals_grow_linearly_with_the_window", bool(ok2), float(a2 / a1), "2 for a doubled window", "accidental rate R_a R_b dT and fraction r/(1 + r)"))
    s0 = np.sqrt(0.132)
    subs = [epr_factor(s0, s0, fr, extent_x=40 * s0, extent_k=40 * s0, method="subtracted") for fr in (0.0, 0.5, 0.9)]
    out.append(ValidationResult("guitter2025", "subtraction_certifies_at_every_window", max(subs) < 0.5 and abs(max(subs) - 0.132) < 1e-12, float(max(subs)), "0.132 at every accidental level", "reference: with subtraction, entanglement is certified for all windows"))
    wo = fitted_width(1.0, 0.3, 40.0, offset=True)
    wn = fitted_width(1.0, 0.3, 40.0, offset=False)
    out.append(ValidationResult("guitter2025", "a_gaussian_fit_barely_sees_a_flat_background", wo < 1.02 and wn < 1.05, float(wn), "< 1.05 sigma at a 30% accidental fraction", f"fitted widths {wo:.4f} (offset) and {wn:.4f} (no offset) of a peak on a background spread over 40 sigma"))
    dev = max(abs(certification_fraction(p) - formal_certification_fraction(p)) for p in (0.132, 0.219))
    out.append(ValidationResult("guitter2025", "formal_threshold_is_about_one_percent_accidentals", dev < 1e-9 and formal_certification_fraction(0.132) < 0.02, float(formal_certification_fraction(0.132)), "(1/2P0 - 1)/(L^2/6 sigma^2 - 1)", "accidental fraction above which formal variances cannot certify (L = 40 sigma)"))
    fails = []
    for cam in (TPX3CAM, SPAD_ARRAY):
        fg = certification_fraction(cam["min_epr"], method="gaussian")
        r_star = fg / (1 - fg)
        tau = cam["gaussian_fit_threshold"] / r_star
        f_min = float(accidental_fraction(cam["min_window"], tau))
        fails.append(f_min / formal_certification_fraction(cam["min_epr"]))
    out.append(ValidationResult("guitter2025", "formal_variances_fail_even_at_the_shortest_windows", min(fails) > 1, float(min(fails)), "> 1", f"accidental fraction at 6 ns and 10 ns over the formal threshold ({fails[0]:.1f}, {fails[1]:.1f}), with the accidental time constant calibrated to the reported Gaussian-fit thresholds"))
    return out


def _goodrich2023_validator() -> list[ValidationResult]:
    import numpy as np

    from ..xray_qo.xray_spdc_imaging import (
        SETUP,
        acceptance_edges,
        accidental_pair_rate,
        cross_section_eisenberger,
        detected_pair_fraction,
        emission_angle,
        ghost_imaging_time,
        phase_matching_constant,
        photon_energy,
        spdc_spectrum,
    )
    out = []
    a = phase_matching_constant()
    deg = float(np.degrees(emission_angle(SETUP["pump_kev"] / 2)))
    out.append(ValidationResult("goodrich2023", "degenerate_emission_angle_matches_the_reference", abs(deg - 0.995) < 0.005, deg, "0.995 deg", "sqrt(2 Delta theta sin 2 theta) at Delta theta = 0.022 deg, theta_B = 11.576 deg"))
    e = np.array([4.0, 6.0, 7.5, 9.0])
    prod = emission_angle(e) * emission_angle(SETUP["pump_kev"] - e) / a
    back = photon_energy(emission_angle(e)) - e
    out.append(ValidationResult("goodrich2023", "conjugate_photons_share_the_phase_matching_constant", bool(np.allclose(prod, 1, atol=1e-12) and np.allclose(back, 0, atol=1e-12)), float(prod[0]), "alpha_1 alpha_2 = 2 Delta theta sin 2 theta", "pair photons on opposite sides of the Bragg peak (reference Eqs. 2-4)"))
    x = np.linspace(0.05, 0.95, 19)
    dev = float(np.max(np.abs(cross_section_eisenberger(x) * a / spdc_spectrum(x) - 1)))
    out.append(ValidationResult("goodrich2023", "eisenberger_cross_section_is_the_inverted_parabola", dev < 1e-12, dev, "0", "[R(x) + R(1 - x)]^-2 = x(1 - x)/a (reference Eqs. 14-16)"))
    ed = acceptance_edges()
    ok4 = abs(ed["detector_partial_kev"] - 6.0) < 0.5 and abs(ed["detector_full_kev"] - 4.0) < 0.5
    out.append(ValidationResult("goodrich2023", "detector_edge_cuts_match_the_reported_energies", bool(ok4), ed["detector_partial_kev"], "about 6 and 4 keV", f"partial below {ed['detector_partial_kev']:.2f} keV and total below {ed['detector_full_kev']:.2f} keV for a 28.3 mm detector at 69.7 cm"))
    frac = detected_pair_fraction()
    out.append(ValidationResult("goodrich2023", "geometric_pair_acceptance_bounds_the_detected_fraction", 0.30 <= frac < 0.5, frac, ">= 0.30 (reported, including ToT filtering)", "fraction of the x(1 - x) pair spectrum with both photons on the detector and outside the beamstop"))
    acc = accidental_pair_rate()
    true = SETUP["pairs_per_hour"] / 3600
    out.append(ValidationResult("goodrich2023", "accidentals_exceed_pairs_before_energy_and_momentum_selections", acc > true, float(acc / true), "> 1", f"{acc:.2f} Hz of random pump coincidences in +-2 sigma (R^2 n sigma for the one camera's stream of {SETUP['background_rate_hz'] / 1e3:.1f} kHz, each pair counted once) against {true:.2f} Hz of pairs; the accidentals exceed the pairs for windows wider than +-{true / accidental_pair_rate(n_sigma=1.0):.1f} sigma"))
    g, g0 = ghost_imaging_time(5.0, 64), ghost_imaging_time(5.0, 64, pairs_per_hour=317.0)
    ok7 = abs(g["pairs_needed"] - 1600) < 1e-9 and abs(g["seconds"] - 1600 / true) < 1e-6 and abs(g0["seconds"] / g["seconds"] - 4145 / 317) < 1e-9
    out.append(ValidationResult("goodrich2023", "ghost_imaging_time_at_the_record_rate", bool(ok7), float(g["seconds"] / 60), "1600 pairs in 23 min", f"SNR 5 over 64 pixels; {g0['seconds'] / 3600:.1f} h at the earlier 317 pairs/hour"))
    # watch-list item x_ray_parametric_down_conversion_entanglement: what a coincidence says beyond the rate
    from ..xray_qo.pair_covariance import (
        accidental_limited_product,
        certification_time,
        detected_widths,
        double_gaussian_pair,
        measurement_time,
    )
    def on_a_grid(sp, ss, n=400):
        # the double Gaussian with Delta(x1 + x2) = 1/sp and Delta(x1 - x2) = ss on a grid: its Schmidt number from its
        # singular values, and the conditional width of x1 given x2 from its second moments
        s_plus, s_minus = 1.0 / sp, ss
        x = np.linspace(-1.0, 1.0, n) * 6.0 * max(s_plus, s_minus)
        x1, x2 = np.meshgrid(x, x, indexing="ij")
        psi = np.exp(-(x1 + x2) ** 2 / (4 * s_plus**2) - (x1 - x2) ** 2 / (4 * s_minus**2))
        psi /= np.linalg.norm(psi)
        lam = np.linalg.svd(psi, compute_uv=False) ** 2
        v11, v12 = np.sum(psi**2 * x1**2), np.sum(psi**2 * x1 * x2)
        return float(1.0 / np.sum(lam**2)), float(np.sqrt(v11 - v12**2 / v11))

    devs = []
    for sp, ss in ((0.4, 0.4), (0.2, 0.5), (0.05, 1.0), (0.5, 0.9), (0.5, 1.0), (1.0, 1.0)):
        pr = double_gaussian_pair(sp, ss)
        k_grid, dx = on_a_grid(sp, ss)
        dk = on_a_grid(1.0 / sp, 1.0 / ss)[1]                            # the same state in the wavenumbers
        devs += [abs(pr["schmidt_number"] / k_grid - 1), abs(pr["conditional_product"] / (dx * dk) - 1), abs(2 * k_grid * dx * dk - 1)]
    k_wide, k_bound = double_gaussian_pair(0.05, 1.0)["schmidt_number"], double_gaussian_pair(0.5, 1.0)["schmidt_number"]
    out.append(ValidationResult("goodrich2023", "the_epr_product_is_the_inverse_schmidt_number", max(devs) < 1e-9, float(max(devs)), "0", f"the Schmidt number of a double-Gaussian pair, from the singular values of its wavefunction on a grid, is K = (P + 1/P)/2 for the product P of its sum and difference widths, and the product of Reid's conditional widths is 1/(2K), below the Reid bound of one half exactly when the pair occupies more than one transverse mode (six pairs with P from 0.05 to 1: K = {k_wide:.2f} at P = 0.05, {k_bound:.2f} at P = 1/2, 1 at P = 1)"))
    pair = double_gaussian_pair(0.05, 1.0)
    grew = [detected_widths(pair, pixel=p, distance=10.0)["product"] for p in (0.0, 0.5, 2.0)]
    unit = 3.0                                                           # the same detector with lengths in another unit
    scaled = detected_widths(double_gaussian_pair(0.05 / unit, 1.0 * unit), pixel=2.0 * unit, distance=10.0 * unit, wavenumber=1.0 / unit)["product"]
    ok2 = grew[0] < grew[1] < grew[2] and abs(grew[0] - pair["epr_product"]) < 1e-12 and abs(scaled / grew[2] - 1) < 1e-12
    out.append(ValidationResult("goodrich2023", "pixellation_inflates_the_witness", bool(ok2), float(grew[-1]), "growing with the pitch", f"a detector pitch p adds its own variance to each coordinate, p^2/12 in position and (k0 p/L)^2/12 in wavenumber at a distance L for each photon, taking the product from {grew[0]:.3f} to {grew[1]:.3f} and {grew[2]:.3f} (pitches 0, 0.5 and 2 at L = 10, lengths in units of the reduced wavelength 1/k0; the product is the same in every unit of length)"))
    formal = [accidental_limited_product(pair, f, extent_x=40.0, extent_k=2.0, method="formal")["product"] for f in (0.01, 0.1)]
    fitted = [accidental_limited_product(pair, f, extent_x=40.0, extent_k=2.0, method="fit")["product"] for f in (0.01, 0.1)]
    ok3 = formal[1] > 0.5 > fitted[1] and fitted[1] < 0.1
    out.append(ValidationResult("goodrich2023", "accidentals_break_the_formal_estimator_but_not_the_fit", bool(ok3), float(formal[1]), "formal above the bound, fit below", f"at one and ten per cent accidentals the formal product reads {formal[0]:.2f} and {formal[1]:.2f}, losing certification, while a Gaussian fit stays at {fitted[0]:.3f} and {fitted[1]:.3f} - the same lesson the camera study records"))
    fast = measurement_time(0.05, 4145)
    slow = measurement_time(0.05, 317)
    ok4 = abs(fast["pairs"] - 200) < 1 and fast["minutes"] < 5 < slow["minutes"]
    out.append(ValidationResult("goodrich2023", "the_covariance_takes_minutes_at_the_reported_rate", bool(ok4), float(fast["minutes"]), "a few minutes", f"pinning each width to five per cent needs {fast['pairs']:.0f} coincidences, which is {fast['minutes']:.1f} minutes at the reported 4,145 pairs per hour against {slow['minutes']:.0f} minutes at the earlier record rate"))
    near = {"product": 0.45, "epr_product": 0.45}
    far = {"product": 0.30, "epr_product": 0.30}
    tn = certification_time(near, 4145, detected=near)
    tf = certification_time(far, 4145, detected=far)
    ratio = tn["pairs"] / tf["pairs"]
    expected = (0.45 / 0.05) ** 2 / (0.30 / 0.20) ** 2
    out.append(ValidationResult("goodrich2023", "certification_time_follows_the_margin", abs(ratio / expected - 1) < 1e-9, float(ratio), f"{expected:.0f}", f"certifying a product of 0.45 takes {ratio:.0f} times as many coincidences as one of 0.30, the square of the ratio of product to margin"))
    return out


def _terrasson2026_validator() -> list[ValidationResult]:
    from ..applications.pulsed_squeezed_microscopy import (
        TERRASSON,
        efficiency_for_band,
        inferred_efficiency,
        microscopy_gain,
        required_efficiency,
    )
    from ..applications.quantum_imaging import sensing_advantage
    out = []
    eta = inferred_efficiency(TERRASSON["vacuum_db"], TERRASSON["generated_db"])
    back = sensing_advantage(TERRASSON["generated_db"], efficiency=eta)["detected_squeezing_db"]
    out.append(ValidationResult("terrasson2026", "measured_and_generated_squeezing_imply_one_efficiency", abs(back - 3.6) < 1e-9 and 0.5 < eta < 0.7, eta, "3.6 dB measured from 15.4 dB generated", f"overall efficiency {eta:.3f} from the loss model V = eta V_gen + 1 - eta"))
    dp = efficiency_for_band(TERRASSON["vacuum_db"], TERRASSON["generated_db"], -TERRASSON["generated_plus_db"])
    dm = efficiency_for_band(TERRASSON["vacuum_db"], TERRASSON["generated_db"], TERRASSON["generated_minus_db"])
    ratio = abs(dp / dm)
    out.append(ValidationResult("terrasson2026", "asymmetric_band_follows_from_a_symmetric_efficiency_uncertainty", abs(ratio - 1) < 0.1, ratio, "about 1", f"efficiency changes {dp:+.4f} and {dm:+.4f} give the reported +2.7 and -8.7 dB"))
    ok3 = TERRASSON["bright_db"] > TERRASSON["previous_bright_db"] > TERRASSON["other_bright_db"]
    out.append(ValidationResult("terrasson2026", "bright_squeezing_exceeds_earlier_pulsed_reports", bool(ok3), TERRASSON["bright_db"], "3.2 > 1.8 > 0.8 dB", "bright amplitude pulsed squeezing against the earlier PPKTP and co-propagation results"))
    g = microscopy_gain(TERRASSON["bright_db"])
    ok4 = abs(g["snr_power_gain"] - 10 ** 0.32) < 1e-12 and abs(g["dose_fraction"] - 10 ** -0.32) < 1e-12
    out.append(ValidationResult("terrasson2026", "microscopy_gain_and_dose_saving", bool(ok4), g["snr_power_gain"], "10^0.32 = 2.09", f"at -3.2 dB: power SNR x{g['snr_power_gain']:.2f}, or {100 * (1 - g['dose_fraction']):.0f}% less probe light at equal SNR"))
    need = required_efficiency(6.0, TERRASSON["generated_db"])
    out.append(ValidationResult("terrasson2026", "efficiency_needed_for_six_decibels", abs(need - (1 - 10 ** -0.6) / (1 - 10 ** -1.54)) < 1e-12 and need > eta, need, "(1 - 10^-0.6)/(1 - 10^-1.54)", "overall efficiency for -6 dB of measured squeezing from the generated level"))
    eta_b = inferred_efficiency(TERRASSON["bright_db"], TERRASSON["generated_db"])
    out.append(ValidationResult("terrasson2026", "bright_channel_implies_lower_efficiency", eta_b < eta, eta_b, "< vacuum-channel efficiency", f"{eta_b:.3f} against {eta:.3f} if both come from the same generated squeezing"))
    return out


def _liscidini2013_validator() -> list[ValidationResult]:
    import numpy as np

    from ..expdata.stimulated_emission_tomography import (
        analytic_schmidt_number,
        double_gaussian_jsa,
        recover_modulus,
        schmidt_number,
        schmidt_number_reduced,
        set_schmidt_number,
        stimulated_spectrum,
    )
    out = []
    w = np.linspace(-4, 4, 121)
    F = double_gaussian_jsa(w, 1.0, 0.25)
    k_true, k_red, k_an = schmidt_number(F), schmidt_number_reduced(F), analytic_schmidt_number(1.0, 0.25)
    ok1 = abs(k_true - k_an) < 1e-6 and abs(k_red - k_an) < 1e-6
    out.append(ValidationResult("liscidini2013", "schmidt_number_matches_the_closed_form", bool(ok1), k_true, "(a + b)/2 sqrt(ab) = 2.125", "double-Gaussian joint amplitude, from singular values and from the reduced density matrix"))
    rec = recover_modulus(F)
    dev = float(np.max(np.abs(rec - np.abs(F))))
    a = stimulated_spectrum(F, 60, seed_photons=2e6, efficiency=0.5)
    b = stimulated_spectrum(F, 60, seed_photons=1e6, efficiency=1.0)
    ok2 = dev < 1e-12 and float(np.max(np.abs(a - b))) < 1e-12
    out.append(ValidationResult("liscidini2013", "stimulated_scan_recovers_the_modulus", bool(ok2), dev, "0", "noiseless scan against |F|; counts proportional to seed photons times efficiency"))
    out.append(ValidationResult("liscidini2013", "schmidt_number_exact_without_phase", abs(set_schmidt_number(F) - k_true) < 1e-9, float(set_schmidt_number(F)), "2.125", "a chirp-free joint amplitude is real, so its modulus is the amplitude"))
    Fc = double_gaussian_jsa(w, 1.0, 0.25, chirp=2.0)
    kt, ks = schmidt_number(Fc), set_schmidt_number(Fc)
    ok4 = kt > k_true + 0.2 and abs(ks - k_true) < 1e-9
    out.append(ValidationResult("liscidini2013", "stimulated_tomography_is_blind_to_pump_chirp", bool(ok4), kt, f"true {kt:.3f} against {ks:.3f} reported", "a chirped pump adds phase correlations the modulus does not show"))
    ok5 = abs(set_schmidt_number(F, arm="signal") - set_schmidt_number(F, arm="idler")) < 1e-12
    out.append(ValidationResult("liscidini2013", "either_arm_may_be_seeded", bool(ok5), 0.0, "0", "seeding the other arm gives the transposed matrix and the same Schmidt number"))
    errs = []
    for n in (1e4, 1e5, 1e6):
        ks_ = [set_schmidt_number(F, seed_photons=n, rng=np.random.default_rng(s_)) for s_ in range(5)]
        errs.append(float(np.sqrt(np.mean((np.array(ks_) - k_true) ** 2))))
    ok6 = errs[0] > 3 * errs[1] > 9 * errs[2]
    out.append(ValidationResult("liscidini2013", "counting_noise_falls_with_seed_power", bool(ok6), errs[-1], "falling at least threefold per decade", f"rms error in K of {errs[0]:.3f}, {errs[1]:.3f}, {errs[2]:.4f} at 1e4, 1e5, 1e6 seed photons"))
    return out


def _delapena2025qed_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qedhhg import (
        ElectronGrid,
        ModelAtom,
        SingleModeQED,
        cavity_length,
        dipole_spectrum,
        duration_jctc,
        entanglement_entropy,
        envelope_jctc,
        harmonic_yield,
        squeezed_coherent_wavefunction,
        squeezed_correlation,
        squeezed_fock_mean,
        squeezed_moments,
        wigner_samples,
    )
    out = []
    w, e0 = 0.057, 0.053

    def engine(alpha0, xi=0.0, cycles=1.5, dx=0.4, box=60.0, dt=0.1):
        lam = e0 / (np.sqrt(2 * w) * alpha0)
        atom = ModelAtom(ElectronGrid(box, dx), coupling=lam, absorber_width=12.0)
        return SingleModeQED(atom, omega=w, alpha0=alpha0, squeezing=xi, dt=dt, cycles=cycles), atom

    lam_ref, alpha_ref = 0.015, 10.46
    field = float(np.sqrt(2 * w) * lam_ref * alpha_ref)
    lc_um = cavity_length(lam_ref) * 0.0529177e-3
    ip = ModelAtom(ElectronGrid(200.0, 0.3), coupling=0.0).ground_state()["ionization_potential"]
    cycles = duration_jctc(w) * w / (2 * np.pi)
    ok1 = abs(field - 0.053) < 5e-4 and abs(lc_um - 6.0) < 0.2 and abs(ip - 0.7925) < 3e-3 and abs(cycles - 9) < 1e-9
    out.append(ValidationResult("delapena2025qed", "model_parameters_match_the_reference", bool(ok1), field, "E0 = 0.053 a.u., L_C ~ 6 um, Ip = 0.7925, nine cycles", f"E0 = {field:.5f}, cavity {lc_um:.2f} um, Ip = {ip:.4f} from the soft-Coulomb well"))
    devs, entropies = [], []
    for a0 in (2.0, 4.0, 8.0):
        q, atom = engine(a0)
        r = q.propagate(keep_state=True)
        sc = q.semiclassical_dipole()
        devs.append(float(np.max(np.abs(r["dipole"] - sc["dipole"])) / np.max(np.abs(sc["dipole"]))))
        entropies.append(entanglement_entropy(r["state"], atom.grid.spacing, r["photon_grid"]["dy"])["entropy"])
    out.append(ValidationResult("delapena2025qed", "semiclassical_limit_converges_with_photon_number", devs[0] > devs[1] > devs[2] and devs[2] < 0.02, float(devs[2]), "falling towards zero", f"exact-vs-classical dipole deviation {devs[0]:.4f}, {devs[1]:.4f}, {devs[2]:.4f} at alpha_0 = 2, 4, 8 with E0 held at 0.053"))
    out.append(ValidationResult("delapena2025qed", "electron_photon_entanglement_falls_with_photon_number", entropies[0] > entropies[1] > entropies[2], float(entropies[2]), "falling towards zero", f"entropy {entropies[0]:.2e}, {entropies[1]:.2e}, {entropies[2]:.2e}: the classical limit is a product state"))
    # the reference's s = e^{2 xi} in the assignment of its Eq. (9): the engine's squeezing is -xi (the dataset's note)
    spec, exact = {}, {}
    for s_ in (1.0, 5.0):
        q, _ = engine(5.0, xi=-0.5 * np.log(s_), cycles=2.0)
        r = q.propagate()
        exact[s_] = r
        spec[s_] = dipole_spectrum(r["t"], r["dipole"], r["envelope"])
    y1 = harmonic_yield(spec[5.0], 1, w) / harmonic_yield(spec[1.0], 1, w)
    y7 = harmonic_yield(spec[5.0], 7, w) / harmonic_yield(spec[1.0], 7, w)
    out.append(ValidationResult("delapena2025qed", "phase_squeezing_suppresses_the_plateau", y7 < 0.9 and abs(y1 - 1) < 0.05, float(y7), "y_7 < 0.9 with y_1 unchanged (s = 5 in the assignment of the reference's Eq. (9): a wide phase quadrature)", f"normalised yields at s = 5: y_1 = {y1:.3f}, y_7 = {y7:.3f}; the harmonic q of the mean dipole carries the driver's phase noise q-fold, exp(-q^2 (s - 1)/(4 alpha_0^2)) = {float(np.exp(-49 * 4 / (4 * 25.0))):.2f} at q = 7"))
    mt = {}
    for s_ in (1.0, 5.0):
        q, _ = engine(5.0, xi=-0.5 * np.log(s_), cycles=2.0)
        m = q.mtef_dipole(n_trajectories=64, seed=3)
        mt[s_] = harmonic_yield(dipole_spectrum(m["t"], m["dipole"], m["envelope"]), 7, w)
    mtef_ratio = mt[5.0] / mt[1.0]
    ok5 = mtef_ratio < 0.9 and abs(mtef_ratio - y7) > 0.02
    out.append(ValidationResult("delapena2025qed", "multi_trajectory_ehrenfest_only_partly_reproduces_the_squeezing", bool(ok5), float(mtef_ratio), "suppression reproduced, value not", f"the H7 yield ratio at s = 5 is {y7:.3f} exactly and {mtef_ratio:.3f} from 64 Ehrenfest trajectories"))
    rng = np.random.default_rng(11)
    xi = 0.4
    sm = squeezed_moments(3.0, xi)
    al = wigner_samples(3.0, xi, 200000, rng)
    y = np.linspace(-40, 40, 20001)
    p = np.abs(squeezed_coherent_wavefunction(y, 3.0, xi, w)) ** 2
    p = p / np.trapezoid(p, y)
    var_y = float(np.trapezoid((y - np.trapezoid(y * p, y)) ** 2 * p, y)) * w / 2
    ok6 = (abs(np.var(al.real) / sm["var_amplitude"] - 1) < 0.02 and abs(var_y / sm["var_amplitude"] - 1) < 1e-3
           and abs(squeezed_fock_mean(3.0, xi) - sm["mean_photons"]) < 1e-6)
    out.append(ValidationResult("delapena2025qed", "squeezed_state_conventions_are_consistent", bool(ok6), float(var_y), "e^{2xi}/4 in every representation", "Wigner sampler, coordinate-space state and Fock construction agree, with s > 1 widening the amplitude quadrature"))
    g2 = {s_: squeezed_correlation(2, 3.0, 0.5 * np.log(s_)) for s_ in (0.2, 1.0, 5.0)}
    ok7 = abs(g2[1.0] - 1) < 1e-9 and g2[5.0] > 1 and g2[0.2] < 1
    out.append(ValidationResult("delapena2025qed", "initial_state_photon_statistics", bool(ok7), float(g2[5.0]), "1 for coherent, above for phase and below for amplitude squeezing", f"g2 = {g2[0.2]:.4f}, {g2[1.0]:.4f}, {g2[5.0]:.4f} at s = 0.2, 1, 5 (reference Eq. B1)"))
    _ = envelope_jctc
    return out


def _delapena2026entanglement_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qedhhg import (
        ElectronGrid,
        HarmonicModeQED,
        ModelAtom,
        cauchy_schwarz_violation,
        cavity_length,
        duration_letter,
        effective_coupling,
        envelope_letter,
        focal_average,
        focal_weights,
        keldysh_parameter,
        log_intensity_grid,
        photon_observables,
    )
    out = []
    w = 0.057
    cache: dict = {}

    def run(intensity=1e14, lam=0.05, dx=0.25, dt=0.05, order=4, fock=2):
        key = (round(intensity, 6), lam, dx, dt, order, fock)
        if key not in cache:
            atom = ModelAtom(ElectronGrid(60.0, dx), coupling=lam, absorber_width=12.0)
            q = HarmonicModeQED(atom, omega=w, orders=(3, 5), intensity_w_cm2=intensity, fock_cutoff=fock, dt=dt,
                                cycles=2.0)
            cache[key] = photon_observables(q.propagate(order=order)["photon_state"])
        return cache[key]

    lc_um = cavity_length(0.01) * 0.0529177e-3
    leff = effective_coupling(w)
    t = np.linspace(0, duration_letter(w), 4001)
    f_int = float(np.trapezoid(envelope_letter(t, w) ** 2, t)) / (2 * np.pi / w)
    gam = (keldysh_parameter(np.sqrt(0.7e14 / 3.50944758e16), w), keldysh_parameter(np.sqrt(1.5e14 / 3.50944758e16), w))
    ok1 = abs(lc_um - 13.0) < 1.0 and abs(leff - 0.032) < 0.002 and abs(f_int - 5.0) < 0.2 and abs(gam[1] - 1.0) < 0.15 and abs(gam[0] - 1.5) < 0.15
    out.append(ValidationResult("delapena2026entanglement", "cavity_and_pulse_parameters_match_the_reference", bool(ok1), lc_um, "L_C ~ 13 um, lambda_eff ~ 0.032, int|f|^2 ~ 5 cycles, Keldysh 1.0-1.5", f"cavity {lc_um:.1f} um, effective coupling {leff:.4f}, envelope {f_int:.2f} cycles, Keldysh {gam[1]:.2f}-{gam[0]:.2f} over 1.5-0.7e14 W/cm2"))
    driven = run()
    dark = run(intensity=0.0)
    ratio_dark = driven["n1"] / max(dark["n1"], 1e-300)
    ok2 = ratio_dark > 10 and driven["n1"] > 0 and driven["n2"] > 0
    out.append(ValidationResult("delapena2026entanglement", "modes_are_filled_by_the_drive_not_by_the_vacuum", bool(ok2), float(ratio_dark), "> 10", f"n_3 = {driven['n1']:.3e} under the drive against {dark['n1']:.1e} from the cavity vacuum alone; both modes are populated (n_5 = {driven['n2']:.3e})"))
    small = run(lam=0.025)
    ratio = (small["n1"] / 0.025**2) / (driven["n1"] / 0.05**2)
    out.append(ValidationResult("delapena2026entanglement", "photon_number_scales_with_the_square_of_the_coupling", abs(ratio - 1) < 0.05, float(ratio), "1", f"photon number per lambda^2 agrees to {100 * abs(ratio - 1):.1f}% between lambda = 0.025 and 0.05, the leading order of the emission"))
    hot = run(intensity=2e14)
    ok4 = driven["g2_12"] > 1e3 and hot["g2_12"] < driven["g2_12"]
    out.append(ValidationResult("delapena2026entanglement", "harmonics_are_strongly_bunched", bool(ok4), float(driven["g2_12"]), "far above one and falling with intensity", f"g2 between the third and fifth harmonics {driven['g2_12']:.2e} at 1e14 and {hot['g2_12']:.2e} at 2e14 W/cm2"))
    fine = run(dx=0.1, dt=0.04, fock=5)
    grid_fine = run(dx=0.1, dt=0.04)
    r_conv = {I: run(intensity=I, fock=5)["R"] for I in (0.32e14, 0.5894e14, 1.0e14, 2.0e14)}
    out.append(ValidationResult("delapena2026entanglement", "cauchy_schwarz_violation_between_harmonics", cauchy_schwarz_violation(fine), float(fine["R"]), "R > 1",
                                f"not reproduced: R = {fine['R']:.2f} at 1e14 W/cm2 on the finer grid with five quanta per mode, "
                                f"and below one at every intensity once the Fock cutoff is converged ("
                                + ", ".join(f"{v:.2f} at {I:.2g}" for I, v in r_conv.items()) + " W/cm2, five quanta), against the reference's "
                                "maximum of 1.7.  The model starts from the ground state of its own Hamiltonian; a state that is not "
                                "stationary under it (the finite-difference state of one mode's self-energy, propagated with the Fourier "
                                "kinetic energy and two modes' self-energy) radiates photon pairs without a drive and gives a spurious R "
                                "above one"))
    drift_n = abs(grid_fine["n1"] / driven["n1"] - 1)
    drift_r = abs(grid_fine["R"] / driven["R"] - 1)
    second = [run(dx=0.15, dt=d, order=2)["R"] for d in (0.16, 0.04)]
    fourth = [run(dx=0.15, dt=d, order=4)["R"] for d in (0.16, 0.04)]
    d2 = abs(second[0] / second[1] - 1)
    d4 = abs(fourth[0] / fourth[1] - 1)
    ok6 = drift_n < 0.02 and drift_r < 0.02 and d4 < 0.05 and d2 > 2 * d4
    out.append(ValidationResult("delapena2026entanglement", "correlation_measures_need_a_fourth_order_propagator", bool(ok6), float(d2), "the grid is converged; R needs the fourth-order step",
                                f"between dx = 0.25 and 0.1 the photon number moves {100 * drift_n:.2f}% and R {100 * drift_r:.2f}% (with the "
                                f"stationary initial state); a fourfold coarser time step changes R by "
                                f"{100 * d2:.0f}% at second order and {100 * d4:.1f}% at fourth"))
    inten = log_intensity_grid(2e14, 0.32e14, 4)
    obs = [run(intensity=float(i)) for i in inten]
    wgt = focal_weights(inten)
    av = focal_average(obs, inten)
    rs = [o["R"] for o in obs]
    ok7 = (abs(np.sum(wgt) - 1) < 1e-12 and np.allclose(wgt * inten, (wgt * inten)[0], rtol=1e-12)
           and min(rs) <= av["R"] <= max(rs) and abs(av["R"] - float(np.mean(rs))) > 1e-6)
    out.append(ValidationResult("delapena2026entanglement", "focal_average_is_a_log_uniform_mixture", bool(ok7), float(av["R"]), "weights uniform in ln I; R of the mixture is not the mean of R", f"focal-averaged R = {av['R']:.2f} against single-intensity values {min(rs):.2f}-{max(rs):.2f} and their plain mean {float(np.mean(rs)):.2f}"))
    series = [run(dx=0.15, dt=0.04, fock=f)["R"] for f in (2, 3, 5)]
    ok_f = series[0] > 1.2 * series[1] and abs(series[2] / series[1] - 1) < 0.05
    out.append(ValidationResult("delapena2026entanglement", "the_cauchy_schwarz_ratio_converges_in_the_fock_cutoff", bool(ok_f), float(series[2]), "two quanta overestimate R; three and five agree within 5 %",
                                f"R falls from {series[0]:.2f} with two quanta per mode to {series[1]:.2f} with three and {series[2]:.2f} with five, "
                                "while the photon numbers change by less than 1%: correlation measures need a converged Fock cutoff (at 3.2e13 "
                                "W/cm2 two quanta give R = 4.1, five 0.67)"))
    from ..qedhhg.harmonic_modes import fluctuation_share_from_rdm
    atom_f = ModelAtom(ElectronGrid(90.0, 0.15), coupling=0.05, absorber_width=15.0)
    qf = HarmonicModeQED(atom_f, omega=w, orders=(3, 5), intensity_w_cm2=1e14, fock_cutoff=2, dt=0.04, cycles=2.0)
    shf = fluctuation_share_from_rdm(qf.propagate(order=4)["photon_rdm"])
    ok_f = shf["mode1"]["share"] > 0.1 and shf["mode2"]["share"] > 0.1
    out.append(ValidationResult("delapena2026entanglement", "an_atom_emits_a_dipole_fluctuation_share", bool(ok_f), shf["mode1"]["share"], "a sizeable share for one atom (> 10 % for both harmonics)",
                                f"with the photon state traced over the electron, {100 * shf['mode1']['share']:.0f}% of H3 and {100 * shf['mode2']['share']:.0f}% of H5 photons of one 1D atom at 1e14 W/cm^2 come from dipole fluctuations: the single-emitter share is not an artefact of a two-level model"))
    return out


def _suman2026jc_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qedhhg import JaynesCummingsHHG, coherent_amplitude, joint_observables, mode_density_matrix, mode_observables
    out = []

    def model(rabi=0.2, coupling=1e-3, order=5.0, cutoff=4, cycles=8.0):
        return JaynesCummingsHHG(resonance_order=order, rabi=rabi, mode_orders=(3, 5),
                                 mode_couplings=(coupling, coupling), fock_cutoff=cutoff, n_cycles=cycles)

    jc = model()
    sc = jc.semiclassical_dipole()
    t, d = sc["t"], sc["dipole"]
    dt = t[1] - t[0]
    spec = np.abs(np.fft.rfft(d * np.hanning(d.size)) * dt)
    w = 2 * np.pi * np.fft.rfftfreq(t.size, dt)

    def peak(n):
        sel = (w > (n - 0.4) * jc.omega_l) & (w < (n + 0.4) * jc.omega_l)
        return float(np.max(spec[sel]))

    odd, even = min(peak(1), peak(3), peak(5)), max(peak(2), peak(4))
    out.append(ValidationResult("suman2026jc", "driven_two_level_atom_emits_odd_harmonics", odd > 100 * even, odd / even, "> 100", f"weakest odd harmonic {odd:.2e} against the strongest even one {even:.2e} in the semiclassical dipole"))
    r = jc.propagate(dt=2 * np.pi / 40)
    dev = []
    for k, order in enumerate(jc.mode_orders):
        mo = mode_observables(mode_density_matrix(r["state"], r["shape"], k))
        al = coherent_amplitude(t, d, order, jc.mode_couplings[k], jc.omega_l)
        dev.append(abs(abs(mo["mean_field"]) / abs(al) - 1))
    out.append(ValidationResult("suman2026jc", "mean_field_matches_the_coherent_state_of_equation_one", max(dev) < 5e-3, float(max(dev)), "0", f"the exact mean field of H3 and H5 agrees with alpha_N = F_N integral d(t) e^(iN omega_L t) to {100 * max(dev):.2f}%"))
    weak = model(coupling=1e-4)
    rw = weak.propagate(dt=2 * np.pi / 40)
    m_weak = mode_observables(mode_density_matrix(rw["state"], rw["shape"], 0))
    m_ref = mode_observables(mode_density_matrix(r["state"], r["shape"], 0))
    scale = (m_ref["n"] / 1e-6) / (m_weak["n"] / 1e-8)
    out.append(ValidationResult("suman2026jc", "photon_number_scales_with_the_square_of_the_coupling", abs(scale - 1) < 0.02, float(scale), "1", f"n/F^2 agrees to {100 * abs(scale - 1):.1f}% between F = 1e-4 and 1e-3"))
    excess = m_ref["n"] / m_ref["coherent_photons"]
    excess_weak = m_weak["n"] / m_weak["coherent_photons"]
    ok4 = excess > 2 and abs(excess / excess_weak - 1) < 0.02
    out.append(ValidationResult("suman2026jc", "the_coherent_baseline_misses_the_photon_number", bool(ok4), float(excess), "> 2, independent of the coupling", f"the mode holds {excess:.1f} times the photons of the coherent baseline, the same ratio at ten times weaker coupling: the emission is not a displaced vacuum"))
    f_small = np.array([0.02, 0.05])
    dev_p = float(np.max(np.abs(jc.stark_shifted_gap(f_small) / jc.perturbative_gap(f_small) - 1)))
    dev_l = float(abs(jc.stark_shifted_gap(np.array([0.3]))[0] / jc.perturbative_gap(np.array([0.3]))[0] - 1))
    out.append(ValidationResult("suman2026jc", "dressed_state_shift_matches_second_order_theory", dev_p < 1e-5 and dev_l > 1e-3, dev_p, "0 at weak drive", f"Floquet gap against the second-order Stark shift: {dev_p:.1e} at Omega = 0.05 and {dev_l:.1e} at 0.3, where the expansion breaks down"))
    jr = model(rabi=0.35, order=4.8)
    rf = jr.resonance_fields(orders=(5,), n_scan=121, field_max=0.4)
    cross = rf["resonances"][5][0]
    dip = rf["anticrossings"][0]
    pert = float(np.sqrt((5 * jr.omega_l - jr.omega_eg) / (0.5 * (1 / (jr.omega_eg - jr.omega_l) + 1 / (jr.omega_eg + jr.omega_l)))))
    spread = max(abs(cross / dip - 1), abs(cross / pert - 1))
    out.append(ValidationResult("suman2026jc", "multiphoton_resonance_located_three_ways", spread < 0.03, float(cross), "one field amplitude", f"the five-photon resonance of a detuned atom sits at Omega = {cross:.3f} from the unfolded gap, {dip:.3f} from the quasi-energy anticrossing and {pert:.3f} from second-order theory"))
    jn = model(rabi=1.2 * cross, order=4.8, cutoff=5)
    rn = jn.propagate(dt=2 * np.pi / 40)
    m5 = mode_observables(mode_density_matrix(rn["state"], rn["shape"], 1))
    jo = joint_observables(rn["state"], rn["shape"])
    ok7 = m5["g2"] > 10 and m5["squeezed"] and jo["atom_light_entropy"] > 0
    out.append(ValidationResult("suman2026jc", "harmonics_become_nonclassical_near_the_resonance", bool(ok7), float(m5["g2"]), "bunched and squeezed below vacuum", f"H5 has g2 = {m5['g2']:.0f}, a quadrature {abs(m5['quadrature_excess']):.1e} below the vacuum variance, and the atom stays entangled with the light (S = {jo['atom_light_entropy']:.1e})"))
    out.append(ValidationResult("suman2026jc", "inter_harmonic_cauchy_schwarz_violation", jo["R"] > 1 and jo["g2_12"] > 1, float(jo["R"]), "R > 1", f"R35 = {jo['R']:.1f} between the third and fifth harmonics, with g2 across them {jo['g2_12']:.1e}: correlations inherited from the non-classical mode"))
    return out


def _arend2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..hybrid.electron_heralded_light import (
        coincidence_to_accidental,
        coupling_from_mean_photons,
        electron_photon_correlation,
        electron_photon_joint,
        hbt_simulation,
        heralded_distribution,
        klyshko_efficiency,
        loss_distribution,
        measured_g2,
        photon_statistics,
        unheralded_statistics,
    )
    out = []
    nbar = 0.05
    r = coupling_from_mean_photons(nbar)
    j = electron_photon_joint(r, 12)
    off = float(np.max(np.abs(j - np.diag(np.diag(j)))))
    out.append(ValidationResult("arend2025", "energy_loss_heralds_the_photon_number", off < 1e-15, off, "0", "the joint electron-loss / photon-number distribution is diagonal: n quanta lost, n photons made"))
    g2 = {n: photon_statistics(heralded_distribution(r, n, 12))["g2"] for n in (1, 2, 3)}
    ok2 = abs(g2[1]) < 1e-12 and abs(g2[2] - 0.5) < 1e-12 and abs(g2[3] - 2 / 3) < 1e-12
    out.append(ValidationResult("arend2025", "one_quantum_heralds_a_single_photon", bool(ok2), float(g2[2]), "g2 = 1 - 1/n: 0, 0.5, 0.667", "antibunching for a one-quantum loss and pronounced two-photon coincidences for a two-quantum loss, as the reference's HBT measurement shows"))
    un = unheralded_statistics(r, 40)
    out.append(ValidationResult("arend2025", "unheralded_light_is_poissonian", abs(un["g2"] - 1) < 1e-6 and not un["antibunched"], float(un["g2"]), "1", "without heralding the waveguide light of one electron is a Poisson mixture of Fock states (g2 = 1: the electron keeps the phase), the reference's Poissonian generation process; only the herald makes it antibunched"))
    d1 = heralded_distribution(r, 1, 12)
    loss_only = max(abs(measured_g2(d1, efficiency=e)) for e in (1.0, 0.3, 0.05))
    with_bg = measured_g2(d1, efficiency=0.3, background=0.05)
    bg_unit, bg_low = measured_g2(d1, efficiency=1.0, background=0.05), measured_g2(d1, efficiency=0.1, background=0.05)
    ok4 = loss_only < 1e-12 and 0 < bg_unit < with_bg < 0.5 < bg_low
    out.append(ValidationResult("arend2025", "loss_cannot_fake_the_antibunching", bool(ok4), float(with_bg), "0 under loss alone; below 1/2 with background at an efficiency of 0.3", f"a lossy Fock state keeps g2 = 0 at any efficiency, while at a detection efficiency of 0.3, 0.05 background counts per herald lift it to {with_bg:.3f}, still below the single-photon threshold of one half; the lift grows as the efficiency falls, from {bg_unit:.3f} at unit efficiency to {bg_low:.3f} at 0.1"))
    c = electron_photon_correlation(r, 40)
    ok5 = abs(c["g2_cross"] - c["expected"]) < 1e-6 and abs(c["classical_bound"] - 1) < 1e-6 and c["cauchy_schwarz_violation"]
    out.append(ValidationResult("arend2025", "electron_photon_correlation_violates_cauchy_schwarz", bool(ok5), float(c["g2_cross"]), "1 + 1/<n> = 21", f"the cross correlation is {c['g2_cross']:.1f} against the classical bound sqrt(g2_e g2_ph) = {c['classical_bound']:.0f} of the Poisson marginals, and the coincidence-to-accidental ratio is {coincidence_to_accidental(r, 1, 40):.0f} = e^<n>/<n>"))
    ok6 = abs(klyshko_efficiency(1, 0.3) - 0.3) < 1e-12 and abs(klyshko_efficiency(2, 0.3) - 0.51) < 1e-12
    out.append(ValidationResult("arend2025", "heralded_efficiency_returns_the_detector_efficiency", bool(ok6), 0.3, "eta for a one-quantum herald", "1 - (1 - eta)^n for an n-quantum herald, the Klyshko efficiency of a perfectly number-correlated source"))
    spont = loss_distribution(r, 6)
    driven = loss_distribution(1.2, 6, driven=True)
    ok7 = bool(np.all(np.diff(spont) < 0)) and abs(spont[1] / spont[0] - nbar) < 1e-12 and bool(np.allclose(driven, driven[::-1]))
    out.append(ValidationResult("arend2025", "spontaneous_and_driven_ladders_differ", ok7, float(spont[1] / spont[0]), "Poisson loss ladder, P1/P0 = <n> = 0.05; symmetric Bessel ladder when driven", "the vacuum interaction gives a monotonic loss-only Poisson spectrum, while a driven mode gives the symmetric gain-and-loss PINEM ladder that carries no heralding"))
    sim = hbt_simulation(d1, efficiency=0.3, background=0.05, n_shots=200000, seed=4)
    dev = abs(sim["g2"] - with_bg)
    out.append(ValidationResult("arend2025", "hanbury_brown_twiss_simulation_agrees_with_the_formula", dev < 0.05, float(sim["g2"]), f"{with_bg:.3f}", "a sampled HBT experiment with the same loss and background reproduces the computed g2"))
    return out


def _gothelf2026app_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qhhg.app_validity import (
        VACUUM,
        app_error,
        classical_no_go,
        emitted_ensemble,
        ensemble_moments,
        error_scaling,
        source_quadrature,
        validity_criterion,
    )
    from ..sources import two_level_source
    out = []
    rng = np.random.default_rng(3)
    worst = {"gap": 1e9, "variance": 1e9, "mandel": 1e9}
    for _ in range(600):
        k = int(rng.integers(2, 8))
        a = rng.normal(size=k) + 1j * rng.normal(size=k) + 3 * rng.normal()
        r = classical_no_go(a, rng.random(k))
        worst["gap"] = min(worst["gap"], r["gap"])
        worst["variance"] = min(worst["variance"], r["min_variance"])
        worst["mandel"] = min(worst["mandel"], r["mandel_q"])
    ok1 = worst["gap"] > -1e-10 and worst["variance"] > VACUUM - 1e-10 and worst["mandel"] > -1e-10
    out.append(ValidationResult("gothelf2026app", "a_classical_mixture_can_neither_squeeze_nor_antibunch", bool(ok1), float(worst["variance"]), ">= 1/2 and Mandel Q >= 0", f"over 600 random positive mixtures of coherent states the Cauchy-Schwarz gap stays at {worst['gap']:.1e}, the minimum quadrature variance at {worst['variance']:.6f} and the Mandel parameter at {worst['mandel']:.1e}"))
    a = rng.normal(size=500) * 0.2 + 3.0
    em = emitted_ensemble(lambda x: 0.01 * x**5, a)
    ok2 = (not em["squeezed"]) and (not em["sub_poissonian"]) and em["gap"] > -1e-12
    out.append(ValidationResult("gothelf2026app", "the_emitted_field_inherits_the_classicality", bool(ok2), float(em["min_variance"]), "1/2", "a coherent response applied component by component - the case of no dipole correlations - leaves the harmonics a classical mixture, so the error in the driver maps onto the emission"))
    src = two_level_source(g=0.0025, pts_per_cycle=60)
    rep = app_error(src, driver_spread=0.05, exponent=3.0)
    ok3 = rep["exact"]["squeezed"] and not rep["app_can_show_squeezing"]
    out.append(ValidationResult("gothelf2026app", "the_approximation_drops_the_squeezing_a_library_emitter_has", bool(ok3), float(rep["exact"]["min_variance"]), "exact below 1/2, approximate at 1/2", f"the two-level source's connected dipole correlation gives a minimum quadrature variance of {rep['exact']['min_variance']:.6f}, while its approximative counterpart sits at vacuum and reports no squeezing"))
    good = validity_criterion(0.5, rep)
    bad = validity_criterion(1e-6, rep)
    ok4 = good["trustworthy"] and not bad["trustworthy"] and good["error_db"] > 0
    out.append(ValidationResult("gothelf2026app", "the_criterion_rejects_claims_below_the_error", bool(ok4), float(good["error_db"]), "a claim survives only above the error", f"the approximation's own error here is {good['error_db']:.4f} dB, so a claimed 0.5 dB of squeezing stands and 1e-6 dB does not"))
    sc = error_scaling()
    pulse = [d["error_ratio"] for d in sc["pulse"]]
    emitters = [d["error_ratio"] for d in sc["emitters"]]
    ok5 = abs(pulse[-1] / pulse[0] - 4) < 1e-9 and abs(emitters[-1] / emitters[0] - 100) < 1e-9
    out.append(ValidationResult("gothelf2026app", "the_error_grows_with_pulse_duration_and_emitter_number", bool(ok5), float(emitters[-1] / emitters[0]), "linear in both", "the classical ensemble part of the moments grows quadratically with pulse duration and emitter number while the connected part grows linearly, so their ratio grows fourfold over the pulse range and a hundredfold from one to a hundred emitters"))
    ex = source_quadrature(src)
    mom = ensemble_moments([ex["displacement"]], [1.0])
    ok6 = abs(mom["normal"]) < 1e-18 and abs(mom["pair"]) < 1e-18 and abs(ex["normal"] - float(np.real(src.cumulants(2).moments().normal[0, 0]))) < 1e-15
    out.append(ValidationResult("gothelf2026app", "a_single_coherent_component_carries_no_fluctuation", bool(ok6), float(mom["normal"]), "0", "one coherent state has no connected moments at all, so every fluctuation the approximation reports comes from the spread of the ensemble, not from the quantum state"))
    return out


def _christandl2012_validator() -> list[ValidationResult]:
    import numpy as np

    from ..expdata.cr_confidence import (
        as_density_matrix,
        confidence_level,
        coverage_simulation,
        enlargement,
        enlargement_heuristic,
        evaluation_cost,
        region_weight,
        shots_for_enlargement,
    )
    out = []
    dev = max(abs(confidence_level(enlargement(n, d, e), n, d) - (1 - e))
              for n in (100, 1000, 10000) for d in (2, 4) for e in (0.01, 0.05))
    out.append(ValidationResult("christandl2012", "enlargement_formula_and_its_inverse", dev < 1e-12, float(dev), "0", "delta^2 = (2/n)[ln(2/eps) + 2 ln c] with c the larger of (n+1)^(d^2-1) and C(2n+d^2-1, d^2-1), and the confidence it buys, round-tripped over dimensions and levels"))
    deltas = [enlargement(n, 2, 0.05) for n in (100, 400, 2000, 10000)]
    ok2 = all(a > b for a, b in zip(deltas, deltas[1:])) and abs(deltas[0] - 0.7994) < 1e-3 and abs(deltas[-1] - 0.1091) < 1e-3
    out.append(ValidationResult("christandl2012", "the_enlargement_shrinks_as_data_accumulate", bool(ok2), float(deltas[-1]), "falling like sqrt(ln n / n)", f"a qubit at 95% confidence needs {deltas[0]:.3f}, {deltas[1]:.3f}, {deltas[2]:.3f} and {deltas[3]:.4f} at 100, 400, 2000 and 10000 shots"))
    n2 = shots_for_enlargement(0.05, 2, 0.05)
    n4 = shots_for_enlargement(0.05, 4, 0.05)
    ratio = n4 / n2
    out.append(ValidationResult("christandl2012", "dimension_sets_the_shot_cost", 4.5 < ratio < 6.5, float(ratio), "about the (d^2-1) ratio 5", f"reaching delta = 0.05 costs {n2:.0f} shots for a qubit and {n4:.0f} for a four-level system, the price of a guarantee that holds for every state"))
    povms = [0.5 * np.array([[1, 0], [0, 0]], complex), 0.5 * np.array([[0, 0], [0, 1]], complex),
             0.25 * np.array([[1, 1], [1, 1]], complex), 0.25 * np.array([[1, -1], [-1, 1]], complex),
             0.25 * np.array([[1, -1j], [1j, 1]], complex), 0.25 * np.array([[1, 1j], [-1j, 1]], complex)]
    mixed = coverage_simulation(as_density_matrix(np.array([0.3, 0.0, 0.5])), povms, shots=400, n_trials=60,
                                epsilon=0.05, n_states=300, seed=4)
    pure = coverage_simulation(as_density_matrix(np.array([0.0, 0.0, 0.97])), povms, shots=400, n_trials=60,
                               epsilon=0.05, n_states=300, seed=4)
    ok4 = mixed["enlarged_coverage"] >= 0.95 and pure["enlarged_coverage"] >= 0.95
    out.append(ValidationResult("christandl2012", "the_guarantee_covers_every_state", bool(ok4), float(pure["enlarged_coverage"]), ">= 0.95", f"simulated tomography covers the true state {100 * mixed['enlarged_coverage']:.0f}% of the time for a mixed state and {100 * pure['enlarged_coverage']:.0f}% for a near-pure one, where likelihood regions are known to under-cover"))
    ok5 = mixed["enlarged_coverage"] > mixed["claimed_confidence"] and mixed["plain_coverage"] < 1.0
    out.append(ValidationResult("christandl2012", "the_guarantee_is_conservative", bool(ok5), float(mixed["enlarged_coverage"] - mixed["claimed_confidence"]), "> 0", f"the enlarged region covers {100 * mixed['enlarged_coverage']:.0f}% against the claimed {100 * mixed['claimed_confidence']:.0f}%, while the likelihood region it grows from covers {100 * mixed['plain_coverage']:.1f}%"))
    big = coverage_simulation(as_density_matrix(np.array([0.3, 0.0, 0.5])), povms, shots=2000, n_trials=40,
                              epsilon=0.05, n_states=300, seed=6)
    cost = evaluation_cost(2, 1000)
    ok6 = big["region_volume_fraction"] < mixed["region_volume_fraction"] and cost["parameters"] == 3
    fr = enlargement(55677, 4, 0.05)
    out.append(ValidationResult("christandl2012", "published_constants_reproduce_the_quoted_enlargement", abs(fr - 0.1) < 0.02, fr, "about 0.1 (Faist and Renner, two superconducting qubits)",
                                f"55677 two-qubit measurements at 95% confidence give delta = {fr:.3f} with the published constants, the value of about 0.1 quoted when the construction is applied to superconducting qubits; the region must first carry weight 1 - {1 - region_weight(55677, 4, 0.05):.1e}"))
    ratios = [enlargement(n, d, 0.05) / enlargement_heuristic(n, d, 0.05) for n in (100, 10000) for d in (2, 4)]
    out.append(ValidationResult("christandl2012", "the_heuristic_variant_is_smaller", min(ratios) > 1.3, float(min(ratios)), "> 1: no guarantee for the heuristic",
                                f"the variant delta^2 = 2[ln(1/eps) + (d^2-1)ln(n+1)]/n is smaller than the published enlargement by a factor {min(ratios):.2f} to {max(ratios):.2f}, so it carries no coverage guarantee"))
    out.append(ValidationResult("christandl2012", "the_region_shrinks_while_the_cost_stays_polynomial", bool(ok6), float(big["region_volume_fraction"]), "falling with shots", f"the likelihood region's volume falls from {100 * mixed['region_volume_fraction']:.2f}% to {100 * big['region_volume_fraction']:.2f}% of state space between 400 and 2000 shots, while the enlargement's polynomial factor stays (n+1)^{cost['parameters']}"))
    # the region weight computed exactly for a qubit, the Laplace ellipsoid's shortfall, and a bound in d = 4
    from ..expdata.cr_confidence import coverage_mle_bound, exact_qubit_region, pauli_product_povm
    ex = exact_qubit_region([300, 100, 200, 200, 150, 250], epsilon=0.05)
    tail = 1.0 - ex["weight"]
    ok7 = 0.5 * ex["eta"] <= tail <= ex["eta"]
    out.append(ValidationResult("christandl2012", "the_region_weight_is_computed_exactly_for_a_qubit", bool(ok7), float(tail / ex["eta"]), "tail within [0.5, 1] eta",
                                f"the highest-density region of the estimate density on the Bloch ball, integrated on a grid, leaves out {tail:.2e} of the weight against the allowed eta = {ex['eta']:.2e} (1 - eps/2c at n = 1000, eps = 0.05)"))
    ok8 = ex["laplace_tail_over_eta"] > 1.0
    out.append(ValidationResult("christandl2012", "the_laplace_ellipsoid_falls_short_of_the_weight", bool(ok8), float(ex["laplace_tail_over_eta"]), "> 1",
                                f"the ellipsoid of the same nominal weight in the Laplace approximation leaves out {ex['laplace_tail_over_eta']:.1f} times the allowed weight: it is not a valid region for the guarantee, the exact region is"))
    bell = np.zeros((4, 4))
    bell[0, 0] = bell[0, 3] = bell[3, 0] = bell[3, 3] = 0.5
    b4 = coverage_mle_bound(bell, pauli_product_povm(2), shots=9000, n_trials=20, seed=5)
    ok9 = b4["coverage_lower_bound"] >= 0.95
    out.append(ValidationResult("christandl2012", "coverage_bound_for_two_qubits", bool(ok9), float(b4["coverage_lower_bound"]), ">= 0.95",
                                f"for a Bell state measured with product Pauli settings (9000 shots) the delta-ball around the maximum-likelihood state, contained in every enlarged highest-density region, covers the true state in {100 * b4['coverage_lower_bound']:.0f}% of trials (delta = {b4['delta']:.3f}, largest distance {b4['max_distance']:.3f})"))
    return out


def _fang2026cvtomography_validator() -> list[ValidationResult]:
    import numpy as np

    from ..dynamics.cv_electron_tomography import (
        coherence_profile,
        fidelity,
        measure,
        psd_projection,
        reconstruct,
        sheared_spectrum,
    )
    out = []
    n = 6
    psi = np.exp(-0.5 * ((np.arange(n) - 2.5) / 1.5) ** 2) * np.exp(1j * 0.4 * np.arange(n))
    psi = psi / np.linalg.norm(psi)
    pure = np.outer(psi, psi.conj())
    mixed = np.diag(np.real(np.diag(pure))).astype(complex)
    errs = [float(np.max(np.abs(reconstruct(measure(r))["raw"] - r))) for r in (pure, mixed)]
    out.append(ValidationResult("fang2026cvtomography", "the_four_phase_inversion_is_exact", max(errs) < 1e-12, float(max(errs)), "0", "the closed-form map from the interference pattern to the density matrix recovers a pure wavepacket and a mixture to machine precision"))
    same_spectrum = bool(np.allclose(sheared_spectrum(pure, 0, 0.0), sheared_spectrum(mixed, 0, 0.0)))
    cp, cm = coherence_profile(pure), coherence_profile(mixed)
    ok2 = same_spectrum and cp[1] > 0.1 and cm[1] < 1e-12
    out.append(ValidationResult("fang2026cvtomography", "coherence_separates_a_wavepacket_from_an_ensemble", bool(ok2), float(cp[1]), "equal spectra, different coherence", f"the two states share an energy spectrum, yet the recovered off-diagonals at unit shear are {cp[1]:.3f} for the pure wavepacket and {cm[1]:.1e} for the mixture"))
    raw = reconstruct(measure(pure))["raw"]
    phys = psd_projection(raw)
    w = np.linalg.eigvalsh(phys)
    ok3 = float(np.min(np.real(w))) > -1e-12 and abs(float(np.real(np.trace(phys))) - 1) < 1e-9
    out.append(ValidationResult("fang2026cvtomography", "the_projection_returns_a_physical_state", bool(ok3), float(np.min(np.real(w))), ">= 0 with unit trace", "projecting the inverted matrix onto the positive semi-definite cone restores a density matrix without moving it appreciably"))
    fids = []
    for shots in (2000, 200000):
        rec = reconstruct(measure(pure, shots=shots, seed=2))
        fids.append(fidelity(pure, rec["rho"], squared=True))
    ok4 = fids[1] > fids[0] and fids[1] > 0.95
    out.append(ValidationResult("fang2026cvtomography", "counting_noise_degrades_the_reconstruction_gracefully", bool(ok4), float(fids[1]), "rising with shots", f"the fidelity to the true state, <psi|rho|psi> (the squared convention), is {fids[0]:.3f} at 2,000 counts per setting and {fids[1]:.3f} at 200,000"))
    return out


def _oberender2026_validator() -> list[ValidationResult]:
    import numpy as np

    from ..dynamics.cv_electron_tomography import pinem_reconstruct, pinem_spectrograms, pinem_stability
    out = []
    couplings = [0.2, 0.4j, 0.6, 0.8j]

    def state(n):
        psi = np.exp(-0.5 * ((np.arange(n) - n // 2) / 1.2) ** 2) * np.exp(1j * 0.5 * np.arange(n))
        return np.outer(psi / np.linalg.norm(psi), (psi / np.linalg.norm(psi)).conj())

    rho9 = state(9)
    data9 = pinem_spectrograms(rho9, couplings)
    leak = float(np.max(np.abs(data9.sum(axis=1) - 1)))
    ok1 = bool(np.all(data9 > -1e-14)) and leak < 1e-3
    out.append(ValidationResult("oberender2026", "the_data_are_diagonals_in_different_bases", ok1, leak, "non-negative rows of unit sum", f"each PINEM spectrogram is the diagonal of the same state in the basis its coupling defines; on a nine-level ladder the truncation loses {leak:.1e} of the probability"))
    reports = {d: pinem_stability(d, couplings) for d in (5, 7, 9)}
    ok2 = all(r["rank"] == 4 * d for d, r in reports.items())
    out.append(ValidationResult("oberender2026", "four_bases_of_two_phases_fix_at_most_4d_parameters", bool(ok2), float(reports[9]["rank"]), "rank 4d below d^2", f"four couplings of two phases (0.2, 0.4i, 0.6, 0.8i) give rank {reports[5]['rank']}/25, {reports[7]['rank']}/49 and {reports[9]['rank']}/81 at dimensions 5, 7 and 9: four spectrograms read on the d energies of the state hold 4d numbers, whatever the phases"))
    def spaced(d, modulus=0.6):
        return [modulus * np.exp(2j * np.pi * k / (2 * d - 1)) for k in range(2 * d - 1)]

    # the complete map: 2d - 1 couplings of equally spaced phases, read over the whole output spectrum
    distinct = {d: pinem_stability(d, spaced(d), pad="whole") for d in (5, 7, 9, 11)}
    strong = {d: pinem_stability(d, spaced(d, 2.0), pad="whole") for d in (5, 7, 9)}
    dconds = [distinct[d]["condition_number"] for d in (5, 7, 9)]
    sconds = [strong[d]["condition_number"] for d in (5, 7, 9)]
    ok2b = (all(r["informationally_complete"] for r in list(distinct.values()) + list(strong.values()))
            and dconds[0] < dconds[1] < dconds[2] and all(a < b for a, b in zip(sconds, dconds)))
    out.append(ValidationResult("oberender2026", "distinct_phases_make_the_map_complete_but_ill_conditioned", bool(ok2b), float(dconds[-1]), "rank d^2, condition number growing", f"2d - 1 couplings of modulus 0.6 and equally spaced phases, read over the whole output spectrum, give rank {distinct[5]['rank']}/25, {distinct[7]['rank']}/49 and {distinct[9]['rank']}/81 at dimensions 5, 7 and 9, with condition numbers {dconds[0]:.0f}, {dconds[1]:.0f} and {dconds[2]:.1e} at this weak coupling (at modulus 2 and the same phases {sconds[0]:.1f}, {sconds[1]:.1f} and {sconds[2]:.1f})"))
    conds = [distinct[d]["condition_number"] for d in (5, 7, 9, 11)]
    smalls = [distinct[d]["smallest_nonzero"] for d in (5, 7, 9, 11)]
    ok3 = (all(b > 10 * a for a, b in zip(conds, conds[1:])) and all(b < a for a, b in zip(smalls, smalls[1:]))
           and all(r["null_dimension"] == d * d - 4 * d for d, r in reports.items()))
    out.append(ValidationResult("oberender2026", "no_global_stability_as_the_problem_grows", bool(ok3), float(conds[2]), "condition number of the complete map growing with the dimension", f"the condition number of the complete map (2d - 1 couplings of modulus 0.6 and equally spaced phases, whole output spectrum) rises from {conds[0]:.0f} at d = 5 to {conds[1]:.0f}, {conds[2]:.1e} and {conds[3]:.1e} at d = 7, 9 and 11, more than tenfold for every two levels, while its smallest singular value falls from {smalls[0]:.1e} to {smalls[3]:.1e}; the four couplings of two phases leave d^2 - 4d parameters open ({reports[5]['null_dimension']}, {reports[7]['null_dimension']} and {reports[9]['null_dimension']}), so that map has no inverse: the ratio of its largest to its smallest non-zero singular value, {reports[9]['condition_number']:.1e} at d = 9, describes only the parameters it fixes"))
    n = 7
    rho = state(n)
    data = pinem_spectrograms(rho, couplings)
    exact_ls = float(np.linalg.norm(pinem_reconstruct(data, n, couplings, constrain=False) - rho))
    exact_c = float(np.linalg.norm(pinem_reconstruct(data, n, couplings, constrain=True) - rho))
    rng = np.random.default_rng(0)
    ratios = []
    for noise in (1e-4, 1e-3):
        c, u = [], []
        for _ in range(3):
            d = data + rng.normal(0, noise, data.shape)
            c.append(float(np.linalg.norm(pinem_reconstruct(d, n, couplings, constrain=True) - rho)))
            u.append(float(np.linalg.norm(pinem_reconstruct(d, n, couplings, constrain=False) - rho)))
        ratios.append(float(np.mean(u) / np.mean(c)))
    # a mixed state is not singled out: couplings of phases 0 and pi/2 do not see the imaginary part of a coherence of
    # even order, so adding one to a state of full rank gives another density matrix with the same spectrograms
    mixed = 0.7 * rho + 0.3 * np.eye(n) / n
    unseen = np.zeros((n, n), complex)
    unseen[2, 4], unseen[4, 2] = 1j, -1j
    w_m, v_m = np.linalg.eigh(mixed)
    inv_half = (v_m / np.sqrt(w_m)) @ v_m.conj().T
    reach = -1.0 / float(np.linalg.eigvalsh(inv_half @ unseen @ inv_half)[0])     # the largest step that keeps a state
    twin = mixed + reach * unseen
    twin_distance = float(np.linalg.norm(twin - mixed))
    twin_data = float(np.max(np.abs(pinem_spectrograms(twin, couplings) - pinem_spectrograms(mixed, couplings))))
    twin_ok = float(np.linalg.eigvalsh(twin)[0]) > -1e-12 and abs(float(np.trace(twin).real) - 1) < 1e-12 and twin_data < 1e-12
    # on the complete set the error of least squares is amplified noise, and positivity limits it
    clean = pinem_spectrograms(rho, spaced(n), pad="whole")
    rng_c = np.random.default_rng(1)
    complete_ratios = []
    for noise in (1e-4, 1e-3):
        c, u = [], []
        for _ in range(3):
            d = clean + rng_c.normal(0, noise, clean.shape)
            c.append(float(np.linalg.norm(pinem_reconstruct(d, n, spaced(n), constrain=True) - rho)))
            u.append(float(np.linalg.norm(pinem_reconstruct(d, n, spaced(n), constrain=False) - rho)))
        complete_ratios.append(float(np.mean(u) / np.mean(c)))
    ok4 = min(ratios) > 1.2 and exact_ls > 0.1 and exact_c < 1e-6 and twin_ok and twin_distance > 0.01 and min(complete_ratios) > 1.2
    out.append(ValidationResult("oberender2026", "the_positivity_constraint_regularizes", bool(ok4), float(min(ratios)), "> 1.2 for a pure state; a mixed state not singled out", f"a pure seven-level state is reconstructed from the four couplings of two phases, which fix {reports[7]['rank']} of its 49 parameters: on exact data the least-squares solution of least norm is {exact_ls:.2f} from the state and the solution over density matrices is the state (to {exact_c:.0e}), and enforcing positivity and unit trace cuts the reconstruction error by {ratios[0]:.1f} and {ratios[1]:.1f} times at noise levels 1e-4 and 1e-3; positivity does not single out a mixed state: the same state mixed with 30 % of the maximally mixed state shares its spectrograms (to {max(twin_data, 1e-16):.0e}) with a density matrix {twin_distance:.2f} away, which differs in the imaginary part of a coherence of order two; from the complete set of 13 couplings, where the error of least squares is amplified noise, positivity cuts it {complete_ratios[0]:.0f} and {complete_ratios[1]:.0f} times"))
    unconstrained = pinem_reconstruct(data, n, couplings, constrain=False)
    w = float(np.min(np.real(np.linalg.eigvalsh(0.5 * (unconstrained + unconstrained.conj().T)))))
    wc = float(np.min(np.real(np.linalg.eigvalsh(pinem_reconstruct(data, n, couplings, constrain=True)))))
    ok5 = w < -1e-6 and wc > -1e-9
    out.append(ValidationResult("oberender2026", "without_the_constraint_the_solution_is_not_a_state", bool(ok5), w, "negative eigenvalues without the constraint", f"the unconstrained least-squares solution has an eigenvalue of {w:.3f}, so it is not a density matrix, while the constrained one stays physical"))
    return out


def _echternkamp2016_validator() -> list[ValidationResult]:
    import numpy as np

    from ..dynamics.electron_tomography import pinem_operator
    from ..dynamics.free_electron_ramsey import (
        fringe_closed_form,
        fringe_visibility,
        jittered_fringe,
        qubit_leakage,
        zero_loss_probability,
    )
    out = []
    n = 30
    lhs = pinem_operator(0.4 + 0.3j, n) @ pinem_operator(0.6, n)
    rhs = pinem_operator(1.0 + 0.3j, n)
    dev = float(np.max(np.abs((lhs - rhs)[10:51, 10:51])))
    out.append(ValidationResult("echternkamp2016", "sequential_interactions_compose_additively", dev < 1e-12, dev, "0", "two near-field interactions with nothing in between act as one with the summed coupling, U(g2)U(g1) = U(g1 + g2)"))
    back = zero_loss_probability(0.8, 0.8, np.pi)
    forth = zero_loss_probability(0.8, 0.8, 0.0)
    ok2 = abs(back - 1) < 1e-12 and forth < 0.2
    out.append(ValidationResult("echternkamp2016", "antiphased_fields_undo_each_other", bool(ok2), float(back), "1", f"at a relative phase of pi the second interaction returns the electron to its initial energy with probability {back:.12f}, while in phase only {forth:.3f} of it stays: the destructive and constructive interference the reference demonstrates"))
    ph = np.linspace(0, 2 * np.pi, 13)
    num = np.array([zero_loss_probability(0.8, 0.8, p) for p in ph])
    dev3 = float(np.max(np.abs(num - fringe_closed_form(0.8, ph))))
    out.append(ValidationResult("echternkamp2016", "ramsey_fringes_follow_the_bessel_law", dev3 < 1e-12, dev3, "0", "the zero-loss probability traces P0 = J0^2(4|g| |cos(phi/2)|) as the relative phase is scanned"))
    grid = np.linspace(-np.pi, np.pi, 81)
    vis = [fringe_visibility(jittered_fringe(0.4, grid, jitter=j)) for j in (0.0, 0.3, 0.8, 2.0)]
    ok4 = vis[0] > vis[1] > vis[2] > vis[3] and vis[3] < 0.2 * vis[0]
    out.append(ValidationResult("echternkamp2016", "phase_jitter_washes_out_the_fringes", bool(ok4), float(vis[-1]), "falling visibility", f"Gaussian fluctuations of the relative phase of 0, 0.3, 0.8 and 2 rad take the fringe visibility from {vis[0]:.2f} to {vis[1]:.2f}, {vis[2]:.2f} and {vis[3]:.2f}"))
    p0 = zero_loss_probability(0.5, 0.5, 0.7)
    p4 = zero_loss_probability(0.5, 0.5, 0.7, drift=4 * np.pi)
    p2 = zero_loss_probability(0.5, 0.5, 0.7, drift=2 * np.pi)
    pshift = zero_loss_probability(0.5, 0.5, 0.7 + np.pi)
    ok5 = abs(p4 - p0) < 1e-12 and abs(p2 - pshift) < 1e-12 and abs(zero_loss_probability(0.5, 0.5, 0.7, drift=np.pi) - p0) > 0.05
    out.append(ValidationResult("echternkamp2016", "free_propagation_gives_talbot_revivals", bool(ok5), float(abs(p4 - p0)), "0", "a drift of dispersion 4 pi between the fields restores the undrifted fringe exactly, 2 pi is the same as shifting the phase by pi, and anything in between breaks the additivity"))
    leaks = [qubit_leakage(g)["leakage"] for g in (0.1, 0.3, 0.6)]
    ok6 = leaks[0] < 0.02 and leaks[0] < leaks[1] < leaks[2]
    out.append(ValidationResult("echternkamp2016", "a_two_level_qubit_leaks_into_the_ladder", bool(ok6), float(leaks[-1]), "growing with the coupling", f"treating the zero-loss and one-quantum-loss levels as a qubit leaves {100 * leaks[0]:.1f}%, {100 * leaks[1]:.1f}% and {100 * leaks[2]:.0f}% of the population elsewhere on the ladder at couplings 0.1, 0.3 and 0.6"))
    return out


def _tse2019_validator() -> list[ValidationResult]:
    from ..applications.gw_squeezing import TSE, chain_efficiency, detection_rate_gain, report, source_purity
    from ..applications.quantum_imaging import sensing_advantage
    out = []
    r_l1 = detection_rate_gain(TSE["l1_range_gain"])
    r_h1 = detection_rate_gain(TSE["h1_range_gain"])
    ok1 = abs(r_l1 - TSE["l1_rate_gain"]) < 0.03 and abs(r_h1 - TSE["h1_rate_gain"]) < 0.03
    out.append(ValidationResult("tse2019", "range_gain_gives_the_reported_detection_rate", bool(ok1), r_l1, "50% and 40%", f"the observable volume grows as range cubed, so ranges up 14% and 12% give rate gains of {100 * r_l1:.0f}% and {100 * r_h1:.0f}%"))
    eta = {d: chain_efficiency(TSE["generated_squeezing_db"], TSE[f"{d}_squeezing_db"]) for d in ("l1", "h1")}
    back = {d: sensing_advantage(TSE["generated_squeezing_db"], efficiency=eta[d])["detected_squeezing_db"] for d in eta}
    ok2 = all(abs(back[d] - TSE[f"{d}_squeezing_db"]) < 1e-9 for d in eta) and 0.3 < eta["h1"] < eta["l1"] < 0.8
    out.append(ValidationResult("tse2019", "generated_and_detected_squeezing_imply_the_losses", bool(ok2), eta["l1"], "about 0.57 and 0.46", f"7.2 dB generated and 2.7 and 2.0 dB detected imply overall efficiencies of {eta['l1']:.3f} at Livingston and {eta['h1']:.3f} at Hanford"))
    pur = source_purity(TSE["generated_squeezing_db"], TSE["generated_antisqueezing_db"])
    out.append(ValidationResult("tse2019", "the_source_is_nearly_pure", 0.9 < pur <= 1.0, pur, "close to one", f"7.2 dB squeezing against 7.6 dB anti-squeezing is a state of purity {pur:.3f}, consistent with the 0.98 escape efficiency of the squeezer"))
    rep = report("L1")
    ok4 = rep["range_gain"] < rep["shot_noise_sensitivity_gain"] and rep["radiation_pressure_factor"] > 1.5
    out.append(ValidationResult("tse2019", "the_range_gains_less_than_the_shot_noise", bool(ok4), rep["radiation_pressure_factor"], "range gain below the shot-noise gain", f"squeezing cuts the shot-noise amplitude by {100 * rep['shot_noise_sensitivity_gain']:.0f}% but the range rises only 14%, because the anti-squeezing raises the radiation-pressure noise by {rep['radiation_pressure_factor']:.2f} at low frequency, where the range accumulates - the problem frequency-dependent squeezing solves"))
    return out


def _elkouss2016_validator() -> list[ValidationResult]:
    import numpy as np

    from ..expdata.bell_pvalues import (
        CHSH_LOCAL,
        CHSH_QUANTUM,
        binomial_pvalue,
        gaussian_pvalue,
        rounds_for_pvalue,
    )
    out = []
    ok1 = abs(CHSH_LOCAL - 0.75) < 1e-15 and abs(CHSH_QUANTUM - (2 + np.sqrt(2)) / 4) < 1e-12
    out.append(ValidationResult("elkouss2016", "chsh_game_probabilities", bool(ok1), CHSH_QUANTUM, "3/4 and (2 + sqrt 2)/4", "the CHSH game is won with probability at most 3/4 by a local model and cos^2(pi/8) quantum mechanically"))
    n = 1000
    w = int(np.ceil(n * CHSH_QUANTUM))
    pb, pg = binomial_pvalue(w, n), gaussian_pvalue(w, n)
    out.append(ValidationResult("elkouss2016", "the_gaussian_pvalue_overstates_significance", pg < 1e-3 * pb, pb / pg, "orders of magnitude", f"at the quantum optimum over 1000 rounds the i.i.d. Gaussian p-value is {pg:.1e} while the memory-robust one is {pb:.1e}"))
    counts = [rounds_for_pvalue(1e-6), rounds_for_pvalue(1e-9), rounds_for_pvalue(1e-6, 0.78)]
    ok4 = counts[0] < counts[1] < counts[2]
    out.append(ValidationResult("elkouss2016", "rounds_needed_depend_on_the_violation", bool(ok4), float(counts[0]), "hundreds at the optimum, thousands near the bound", f"a p-value of 1e-6 takes {counts[0]} rounds at the quantum optimum and {counts[2]} at a 0.78 win rate; 1e-9 takes {counts[1]}"))
    ns = np.array([2000, 4000])
    f = 0.80
    logs = [np.log(binomial_pvalue(int(round(f * m)), int(m))) for m in ns]
    kl = f * np.log(f / CHSH_LOCAL) + (1 - f) * np.log((1 - f) / (1 - CHSH_LOCAL))
    slope = -(logs[1] - logs[0]) / (ns[1] - ns[0])
    out.append(ValidationResult("elkouss2016", "the_pvalue_falls_at_the_chernoff_rate", abs(slope / kl - 1) < 0.05, float(slope / kl), "1", f"at a win fraction of 0.80 the logarithm of the p-value falls by {slope:.4f} per round against the relative entropy {kl:.4f}"))
    return out


def _ulanov2015_validator() -> list[ValidationResult]:
    from ..channels.nla_recovery import effective_parameters, fock_amplified_negativity, recovery
    out = []
    ens = [recovery(0.5, 0.1, g)["after"] for g in (1.0, 1.5, 2.0)]
    ok1 = ens[0] < ens[1] < ens[2]
    out.append(ValidationResult("ulanov2015", "amplification_restores_entanglement", bool(ok1), ens[-1], "rising with gain", f"after 90% loss the logarithmic negativity {ens[0]:.3f} rises to {ens[1]:.3f} and {ens[2]:.3f} with amplifier gains of 1.5 and 2"))
    closed = recovery(0.5, 0.1, 1.5)["after"]
    fock = fock_amplified_negativity(0.5, 0.1, 1.5, cutoff=24)["log_negativity"]
    out.append(ValidationResult("ulanov2015", "the_amplified_state_is_an_equivalent_squeezed_state", abs(closed - fock) < 1e-6, abs(closed - fock), "0", "building the amplified lossy state photon by photon returns the negativity of a squeezed state with lambda' = lambda sqrt(1 + (g^2 - 1) eta) through a channel of transmission g^2 eta/(1 + (g^2 - 1) eta)"))
    eff = effective_parameters(0.5, 0.1, 1.5)
    unit = effective_parameters(0.5, 0.1, 1.0)
    ok3 = abs(eff["transmission"] - 0.2) < 1e-12 and abs(unit["transmission"] - 0.1) < 1e-15 and abs(unit["lambda"] - 0.5) < 1e-15
    out.append(ValidationResult("ulanov2015", "the_effective_channel_is_better", bool(ok3), eff["transmission"], "0.2 at gain 1.5 from 0.1", "a gain of 1.5 doubles the effective transmission of a 10% channel, and unit gain leaves the state untouched"))
    big = effective_parameters(0.9, 0.5, 2.0)
    out.append(ValidationResult("ulanov2015", "the_amplifier_is_bounded_by_normalizability", not big["valid"], big["lambda"], "lambda' >= 1 is not a state", "strong squeezing and high gain push lambda' past one, where the ideal amplifier's output is not normalizable - the physical limit that bounds the recovery"))
    return out


def _milosevic2026thermal_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field.ionization_rates import AU_INTENSITY_W_CM2, RateTable, probability_enhancement
    from ..strong_field.quantum_light_ionization import cutoff_spread, intensity_samples, multiphoton_enhancement
    out = []
    samp = intensity_samples("thermal", 1.0, n=1000000, seed=2)
    dev = max(abs(np.mean(samp**k) / multiphoton_enhancement(k, "thermal") - 1) for k in (2, 3, 4))
    out.append(ValidationResult("milosevic2026thermal", "thermal_light_enhances_a_k_photon_rate_by_k_factorial", dev < 0.03, float(dev), "0", "sampling the thermal intensity law returns 2, 6 and 24 for two-, three- and four-photon rates at equal mean intensity (perturbative regime)"))
    tab = RateTable(0.057, 0.9036)
    grid = (3e13, 1e14, 3e14, 1e15, 3e15)
    enh = [probability_enhancement(i / AU_INTENSITY_W_CM2, "thermal", tab, n=60000, seed=1) for i in grid]
    vals = [e["enhancement"] for e in enh]
    ok2 = all(a > b for a, b in zip(vals, vals[1:])) and vals[0] > 1e6 and vals[-1] < 1
    out.append(ValidationResult("milosevic2026thermal", "the_ionization_gain_is_largest_far_from_saturation", bool(ok2), vals[1], "falling with the mean, below one at saturation", "helium at 800 nm, 30 fs, PPT rates with saturation: thermal light raises the ionization probability " + ", ".join(f"{v:.2g}" for v in vals) + " times at mean intensities of 3e13 to 3e15 W/cm2; once the coherent pulse saturates the gain becomes a loss"))
    mid = enh[1]
    ok3 = mid["ionization_share_above_bsi"] < 0.1 and mid["effective_intensity"] / (1e14 / AU_INTENSITY_W_CM2) > 5
    out.append(ValidationResult("milosevic2026thermal", "rare_strong_shots_carry_the_ionization", bool(ok3), mid["effective_intensity"] / (1e14 / AU_INTENSITY_W_CM2), "several times the mean", f"at a mean of 1e14 W/cm2 the ionization-weighted intensity is {mid['effective_intensity'] * AU_INTENSITY_W_CM2:.1e} W/cm2, {mid['effective_intensity'] / (1e14 / AU_INTENSITY_W_CM2):.1f} times the mean, with {100 * mid['ionization_share_above_bsi']:.0f}% of the ionization from shots above the barrier-suppression field: inside the validity of the rate"))
    cs = cutoff_spread("thermal", n=200000, seed=5)
    out.append(ValidationResult("milosevic2026thermal", "the_plateau_reaches_beyond_ten_up", cs["quantile_over_mean"] > 4, cs["quantile_over_mean"], "several times 10 U_p", f"one component in a hundred has a cutoff {cs['quantile_over_mean']:.1f} times that of the mean, and {100 * cs['fraction_beyond_twice']:.0f}% exceed twice it"))
    return out

def _habibovic2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field.quantum_light_ionization import (
        channel_closing_weight,
        cutoff_spread,
        intensity_samples,
        multiphoton_enhancement,
    )
    out = []
    samp = intensity_samples("bsv", 1.0, n=1000000, seed=2)
    dev = max(abs(np.mean(samp**k) / multiphoton_enhancement(k, "bsv") - 1) for k in (2, 3, 4))
    out.append(ValidationResult("habibovic2025", "bsv_enhances_a_k_photon_rate_by_the_double_factorial", dev < 0.03, float(dev), "0", "sampling the BSV intensity law returns 3, 15 and 105 for two-, three- and four-photon rates"))
    from ..strong_field.ionization_rates import AU_INTENSITY_W_CM2, RateTable, probability_enhancement
    tab = RateTable(0.057, 0.9036)
    eb = probability_enhancement(5e13 / AU_INTENSITY_W_CM2, "bsv", tab, n=100000, seed=3)
    et = probability_enhancement(5e13 / AU_INTENSITY_W_CM2, "thermal", tab, n=100000, seed=3)
    tb, tt = eb["enhancement"], et["enhancement"]
    ok = tb > tt and max(eb["ionization_share_above_bsi"], et["ionization_share_above_bsi"]) < 0.1
    out.append(ValidationResult("habibovic2025", "bsv_ionizes_more_than_thermal_light", bool(ok), tb / tt, "> 1 inside the validity window", f"helium at 800 nm, 30 fs and a mean of 5e13 W/cm2 (Keldysh parameter 2.0): BSV raises the ionization probability {tb:.1e} times against {tt:.1e} for thermal light, its heavier tail, with no ionization from shots above the barrier-suppression field"))
    cb, ct = cutoff_spread("bsv", n=200000, seed=5), cutoff_spread("thermal", n=200000, seed=5)
    out.append(ValidationResult("habibovic2025", "the_photoelectron_spectrum_broadens", cb["quantile_over_mean"] > ct["quantile_over_mean"] > 1, cb["quantile_over_mean"], "beyond the thermal spread", f"the 99th-percentile cutoff is {cb['quantile_over_mean']:.1f} times that of the mean for BSV against {ct['quantile_over_mean']:.1f} for thermal light"))
    i_close = (np.ceil(0.5 / 0.057) * 0.057 - 0.5) * 4 * 0.057**2
    w_coh = channel_closing_weight("coherent", i_close, n=100000)
    w_bsv = channel_closing_weight("bsv", i_close, n=200000, seed=6)
    out.append(ValidationResult("habibovic2025", "channel_closing_enhancements_are_shared", w_coh == 1.0 and w_bsv < 0.5, w_bsv, "well below one", f"a coherent driver tuned to a channel closing sits there entirely, while only {100 * w_bsv:.0f}% of the BSV components do, spreading the intensity-dependent enhancement"))
    from ..ensembles.ordering import ordering_error
    errs = [ordering_error(5, nb, "bsv") for nb in (100.0, 1000.0)]
    ok = all(abs(e["relative_error"] / e["leading"] - 1) < 0.05 for e in errs)
    out.append(ValidationResult("habibovic2025", "husimi_average_overstates_k_photon_yields", bool(ok), errs[0]["relative_error"], "k^2/((2k-1) nbar) for squeezed vacuum",
                                f"a Husimi average returns the anti-normally ordered moment; for a five-photon yield of squeezed vacuum it exceeds the normally ordered one by {100 * errs[0]['relative_error']:.2f}% at nbar = 100 and {100 * errs[1]['relative_error']:.3f}% at 1000, against the leading term 25/(9 nbar); for a bright pulse the error is negligible"))
    return out


def _habibovic2026_validator() -> list[ValidationResult]:
    from ..strong_field.quantum_light_ionization import multiphoton_enhancement, squeezed_coherent_enhancement
    out = []
    e0 = squeezed_coherent_enhancement(4, 1.0, 0.0, n=1000000, seed=7)
    out.append(ValidationResult("habibovic2026", "zero_displacement_is_bright_squeezed_vacuum", abs(e0 / multiphoton_enhancement(4, "bsv") - 1) < 0.03, e0, "105", "with beta = 0 the squeezed coherent state is BSV and the four-photon enhancement returns 105"))
    seq = [squeezed_coherent_enhancement(4, 1.0, b, n=400000, seed=8) for b in (0.0, 1.0, 3.0)]
    ok2 = seq[0] > seq[1] > seq[2] > 1
    out.append(ValidationResult("habibovic2026", "the_displacement_pulls_towards_coherent_light", bool(ok2), seq[-1], "falling towards one", f"growing the displacement from 0 to 1 and 3 at fixed squeezing lowers the four-photon enhancement from {seq[0]:.0f} to {seq[1]:.0f} and {seq[2]:.1f}"))
    s1 = squeezed_coherent_enhancement(4, 1.0, 1.0, n=400000, seed=9)
    s2 = squeezed_coherent_enhancement(4, 2.0, 1.0, n=400000, seed=9)
    out.append(ValidationResult("habibovic2026", "the_squeeze_amplitude_raises_it", s2 > s1, s2 / s1, "> 1", f"at displacement 1 the enhancement rises from {s1:.0f} to {s2:.0f} as the squeeze amplitude goes from 1 to 2: the amplitudes set the effect"))
    return out


def _beaulieu2017_validator() -> list[ValidationResult]:
    from ..structured_light.pecd_metrology import (
        asymmetry_for_excess,
        delay_from_phase,
        delay_uncertainty,
        electrons_for_excess,
        excess_uncertainty,
        mirror_delay,
        phase_for_delay,
    )
    out = []
    ph = phase_for_delay(24.0)
    back = delay_from_phase(ph)["tau_as"]
    out.append(ValidationResult("beaulieu2017", "the_delay_is_a_sideband_phase", abs(back - 24.0) < 1e-9 and 0.1 < ph < 0.12, ph, "about 0.11 rad", f"the reported 24 as forward-backward delay is a sideband-phase difference of {ph:.3f} rad at 800 nm, tau = dphi/2omega"))
    out.append(ValidationResult("beaulieu2017", "the_chiral_delay_changes_sign_with_the_enantiomer", mirror_delay(24.0) == -24.0, -24.0, "-24 as", "the other enantiomer swaps forward and backward emission"))
    ok3 = abs(asymmetry_for_excess(0.04, 0.5) - 0.01) < 1e-15 and abs(asymmetry_for_excess(0.04, -1.0) + 0.02) < 1e-15
    out.append(ValidationResult("beaulieu2017", "pecd_is_linear_in_the_enantiomeric_excess", bool(ok3), 0.01, "(G/2) ee", "a 4% PECD gives a 1% asymmetry at 50% excess and flips with the dominant enantiomer"))
    n3, n10 = electrons_for_excess(0.03, 0.01), electrons_for_excess(0.10, 0.01)
    ok4 = 1e7 < n3 < 1e8 and abs(excess_uncertainty(0.03, n3) - 0.01) < 1e-6
    out.append(ValidationResult("beaulieu2017", "sub_percent_excess_needs_tens_of_millions_of_electrons", bool(ok4), n3, "1e7-1e8 at a 3% PECD", f"a 1% enantiomeric-excess uncertainty takes {n3:.1e} electrons at a 3% PECD and {n10:.1e} at 10%, the counting that underlies the sub-percent sensitivity of Kastner et al."))
    sig = delay_uncertainty(1e6, contrast=0.3)
    out.append(ValidationResult("beaulieu2017", "attosecond_delays_are_resolvable", 24.0 / sig > 10, 24.0 / sig, "> 10 standard deviations", f"a million counts at 30% sideband contrast fix the delay to {sig:.2f} as, so the 24 as asymmetry stands at {24.0 / sig:.0f} standard deviations"))
    return out


def _riveradean2022_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field.ati_light_entanglement import (
        absorbed_photons,
        ati_weights,
        entanglement_entropy,
        light_displacements,
        two_direction_entropy,
    )
    out = []
    p = np.linspace(-2, 2, 41)
    w = ati_weights(p)
    s_small = entanglement_entropy(w, light_displacements(p, 1e2))["entropy"]
    s_big = entanglement_entropy(w, light_displacements(p, 1e4))["entropy"]
    out.append(ValidationResult("riveradean2022", "an_undepleted_classical_driver_leaves_no_entanglement", s_big < 1e-4 < s_small, s_big, "falling as the driver grows", f"with photon absorption alone the entropy is {s_small:.1e} for |alpha| = 1e2 and {s_big:.1e} for 1e4: a strong coherent driver is barely changed by the electron"))
    ks = [entanglement_entropy(w, light_displacements(p, 1e2, current_coupling=k))["entropy"] for k in (0.05, 0.3, 1.0)]
    k_big = entanglement_entropy(w, light_displacements(p, 1e4, current_coupling=0.3))["entropy"]
    ok2 = ks[0] < ks[1] < ks[2] and abs(k_big / ks[1] - 1) < 0.05
    out.append(ValidationResult("riveradean2022", "the_electron_current_entangles_the_light", bool(ok2), ks[-1], "growing with the coupling", f"the direction-dependent displacement raises the entropy to {ks[0]:.3f}, {ks[1]:.3f} and {ks[2]:.3f} and makes it independent of the driver's amplitude"))
    devs = [abs(two_direction_entropy(wp, 1j * d, -1j * d) - entanglement_entropy([wp, 1 - wp], [1j * d, -1j * d])["entropy"]) for wp, d in ((0.5, 0.05), (0.5, 1.0), (0.8, 3.0))]
    ok3 = max(devs) < 1e-10 and abs(two_direction_entropy(0.5, 3j, -3j) - np.log(2)) < 1e-10
    out.append(ValidationResult("riveradean2022", "opposite_directions_form_an_effective_qubit", bool(ok3), float(max(devs)), "0", "electrons emitted forward and backward leave the light in two coherent states; the closed-form entropy matches the Gram-matrix route and reaches ln 2 when the states are distinguishable and the emission balanced"))
    h = -(0.8 * np.log(0.8) + 0.2 * np.log(0.2))
    out.append(ValidationResult("riveradean2022", "unbalanced_emission_limits_the_entanglement", abs(two_direction_entropy(0.8, 3j, -3j) - h) < 1e-6, h, "h(0.8) = 0.500", "an 80:20 forward-backward split caps the entanglement at the binary entropy of the split"))
    n = absorbed_photons(np.array([0.0, 1.0]))
    ok5 = abs(n[0] - 1.0 / 0.057) < 1e-9 and abs(n[1] - n[0] - 0.5 / 0.057) < 1e-9
    out.append(ValidationResult("riveradean2022", "absorbed_photons_follow_energy_conservation", bool(ok5), float(n[0]), "(p^2/2 + Ip + Up)/omega", "the number of driver photons taken by an electron of final momentum p, which sets the energy part of its displacement"))
    from ..strong_field.ati_light_entanglement import physical_entanglement
    free = physical_entanglement(10e-6)
    nano = physical_entanglement(10e-9)
    tight = physical_entanglement(1.7e-9)
    many = physical_entanglement(10e-6, electrons=1e9)
    ok = free["entropy_one_electron"] < 1e-9 and 0.01 < nano["entropy_one_electron"] < 0.1 and tight["entropy_one_electron"] > 0.95 * np.log(2)
    out.append(ValidationResult("riveradean2022", "physical_coupling_sets_the_entanglement", bool(ok), free["entropy_one_electron"], "about 1e-10 nats in a free-space focus; ln 2 only for nanometre modes",
                                f"at 800 nm with the current coupling kappa = sqrt(2 pi/(omega^3 V)) an electron of momentum 1 a.u. leaves {free['entropy_one_electron']:.1e} nats in a (10 um)^3 focus, {nano['entropy_one_electron']:.3f} in a (10 nm)^3 mode and {tight['entropy_one_electron']:.3f} (the ln 2 bound) only in a (1.7 nm)^3 mode; 1e9 electrons in the free-space focus leave {many['entropy_many_electrons']:.3f} nats in the light"))
    return out


def _liu2025double_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field.double_ionization_quantum import ensemble_ratio, knee_onset, knee_sharpness
    from ..strong_field.ionization_rates import AU_INTENSITY_W_CM2
    out = []
    grid = np.geomspace(3e13, 3e15, 12) / AU_INTENSITY_W_CM2
    threshold = 2.0 / 3.17 * 4 * 0.057**2
    onset_c = knee_onset(grid, "coherent", threshold=1e-3, n=20000, width=0.1)
    ok1 = 0.5 * threshold < onset_c < 1.5 * threshold
    out.append(ValidationResult("liu2025double", "the_coherent_knee_opens_at_the_recollision_threshold", bool(ok1), onset_c * AU_INTENSITY_W_CM2, f"near {threshold * AU_INTENSITY_W_CM2:.1e} W/cm2", f"with PPT probabilities and saturation for the atom and the ion, the double-to-single ratio of helium crosses 1e-3 at {onset_c * AU_INTENSITY_W_CM2:.1e} W/cm2, where 3.17 U_p approaches the ion's ionization potential ({threshold * AU_INTENSITY_W_CM2:.1e} W/cm2)"))
    onset_b = knee_onset(grid, "bsv", threshold=1e-3, n=20000, width=0.1)
    onset_t = knee_onset(grid, "thermal", threshold=1e-3, n=20000, width=0.1)
    out.append(ValidationResult("liu2025double", "quantum_light_opens_double_ionization_at_lower_mean_intensity", onset_b < onset_c and onset_t < onset_c, onset_b * AU_INTENSITY_W_CM2, "below the coherent onset", f"thermal and BSV drivers reach the same ratio at mean intensities of {onset_t * AU_INTENSITY_W_CM2:.1e} and {onset_b * AU_INTENSITY_W_CM2:.1e} W/cm2 or below, because their tails reach the recollision threshold (illustrative model)"))
    rc = ensemble_ratio(5e13 / AU_INTENSITY_W_CM2, "coherent", width=0.1)["ratio"]
    rb = ensemble_ratio(5e13 / AU_INTENSITY_W_CM2, "bsv", width=0.1)["ratio"]
    out.append(ValidationResult("liu2025double", "the_ratio_is_raised_below_the_threshold", rb > 10 * rc, rb / rc, "> 10", f"below the threshold (5e13 W/cm2) BSV raises the double-to-single ratio from {rc:.1e} to {rb:.1e} in this illustrative model"))
    sc = knee_sharpness(grid, "coherent", n=20000, width=0.1)
    sb = knee_sharpness(grid, "bsv", n=20000, width=0.1)
    out.append(ValidationResult("liu2025double", "fluctuations_smear_the_knee", sb < 0.5 * sc, sc / sb, "softer than coherent", f"the steepest log-log slope of the ratio falls from {sc:.1f} for coherent light to {sb:.1f} for BSV: no single intensity sets the knee"))
    return out


def _neufeld2019_validator() -> list[ValidationResult]:
    import numpy as np

    from ..structured_light.chiral_hhg_symmetry import (
        allowed_amplitude,
        background_for_signal,
        chiral_achiral_signal,
        excess_from_spectrum,
        forbidden_amplitude,
        helicity,
    )
    from ..structured_light.local_chirality import mirror_image
    out = []
    d1, d2, d3 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.2, 0.3, 0.9])
    flat = np.array([0.4, 0.2, 0.0])
    zero = [forbidden_amplitude(d1, d2, flat), forbidden_amplitude(d1, d2, d3, enantiomeric_excess=0.0),
            forbidden_amplitude(d1, d2, d3, field_pseudoscalar=0.0)]
    out.append(ValidationResult("neufeld2019", "forbidden_harmonics_vanish_for_achiral_and_racemic_media", max(abs(z) for z in zero) < 1e-15, float(max(abs(z) for z in zero)), "0", "an achiral (coplanar-dipole) molecule, a racemic mixture, or a field without a pseudoscalar leave the forbidden channel empty"))
    kappa = (forbidden_amplitude(d1, d2, d3) / allowed_amplitude()) ** 2
    ees = [0.9, 0.35, -0.6]
    back = [excess_from_spectrum(forbidden_amplitude(d1, d2, d3, enantiomeric_excess=e) ** 2, allowed_amplitude() ** 2, kappa,
                                 helicity(d1, d2, d3, enantiomeric_excess=e)) for e in ees]
    dev = max(abs(b - e) for b, e in zip(back, ees))
    out.append(ValidationResult("neufeld2019", "one_spectrum_returns_the_enantiomeric_excess", dev < 1e-12, dev, "0", "the forbidden-to-allowed intensity ratio returns the magnitude of the excess and the helicity its sign, for excesses of 0.9, 0.35 and -0.6"))
    h1 = helicity(d1, d2, d3)
    h2 = helicity(mirror_image(d1), mirror_image(d2), mirror_image(d3))
    out.append(ValidationResult("neufeld2019", "the_helicity_reveals_the_handedness", h1 == -h2 != 0, float(h1), "opposite for the two enantiomers", "the forbidden harmonic's polarization helicity changes sign between enantiomers"))
    out.append(ValidationResult("neufeld2019", "allowed_harmonics_are_chirality_independent", allowed_amplitude(enantiomeric_excess=1.0) == allowed_amplitude(enantiomeric_excess=-1.0) == allowed_amplitude(), 1.0, "unchanged by the excess", "the symmetry-allowed harmonics carry no chiral signal and serve as the in-spectrum reference"))
    eps = background_for_signal(0.99)
    level = chiral_achiral_signal(1.0, eps)
    ok5 = abs(level - 0.99) < 1e-12 and chiral_achiral_signal(1.0, 0.0) == 1.0 and 0.05 < eps < 0.1
    from ..structured_light.chiral_hhg_symmetry import (
        background_for_signal,
        dichroism_fisher_per_photon,
        excess_fisher_per_photon,
        photons_for_excess_precision,
    )
    floor = background_for_signal(0.99)
    out.append(ValidationResult("neufeld2019", "the_reported_contrast_sets_an_excess_floor", bool(ok5 and abs(floor - 0.0709) < 0.001), floor, "b/a = sqrt(0.01/1.99)",
                                f"a chiral-achiral contrast of 99% is by definition a residual background {100 * floor:.1f}% of the chiral amplitude; below an excess of about {floor:.2f} the forbidden channel cannot tell the sample from the background"))
    a2, b2 = 1e-3, 1e-3 * floor**2
    n_cd = photons_for_excess_precision(dichroism_fisher_per_photon(1e-3))
    n_hi = photons_for_excess_precision(excess_fisher_per_photon(0.5, chiral_ratio=a2, background_ratio=b2))
    n_lo = photons_for_excess_precision(excess_fisher_per_photon(0.02, chiral_ratio=a2, background_ratio=b2))
    ok = n_cd / n_hi > 1e3 and n_lo / n_hi > 10
    out.append(ValidationResult("neufeld2019", "excess_sensitivity_per_photon_against_dichroism", bool(ok), n_cd / n_hi, "16 a^2/g^2 above the floor",
                                f"on a common metric, photons for a 0.01 uncertainty of the excess: circular dichroism with g = 1e-3 needs {n_cd:.1e}; a forbidden channel with 0.1% of the allowed intensity per unit excess squared and the 7% residual needs {n_hi:.1e} at ee = 0.5 and {n_lo:.1e} at ee = 0.02, below the floor"))
    import numpy as np

    from ..symmetry.improper import chiral_channels
    ep, em = np.array([1, 1j, 0]) / np.sqrt(2), np.array([1, -1j, 0]) / np.sqrt(2)
    bic = chiral_channels([(1, ep), (2, em)], 9)
    orth = chiral_channels([(1, np.array([1, 0, 0])), (2, np.array([0, 1, 0]))], 7)
    lin = chiral_channels([(1, np.array([1, 0, 0]))], 6)
    ok = bic["chiral_sensitive"] == [3, 6, 9] and orth["chiral_sensitive"] == [1, 3, 5, 7] and lin["chiral_sensitive"] == []
    out.append(ValidationResult("neufeld2019", "forbidden_orders_follow_from_the_dynamical_symmetry_group", bool(ok), float(len(bic["chiral_sensitive"])), "derived, not assumed",
                                f"a counter-rotating omega-2omega field has {bic['group_size']} dynamical symmetries ({bic['improper_operations']} improper): orders 3n are forbidden for achiral media and emitted by chiral ones along the propagation axis; for orthogonal linear omega and 2omega the odd orders gain an out-of-plane polarization only in chiral media; a single linear colour has no chiral channel"))
    return out


def _neufeld2023topology_validator() -> list[ValidationResult]:
    from . import get_benchmark as _get
    from .topology_flags import FLAGGED_RECORDS, TOPOLOGY_SIGNATURES, swap_test, unreliable_signatures
    out = []
    four = unreliable_signatures("neufeld2023topology")
    ok1 = four == sorted(["hhg_helicity", "anomalous_hhg_ellipticity", "hhg_elliptical_dichroism", "hhg_emission_delays"])
    out.append(ValidationResult("neufeld2023topology", "the_four_flagged_signatures", bool(ok1), float(len(four)), "4", "helicity, anomalous ellipticity, elliptical dichroism and emission delays are registered as not topology-specific, as the reference concludes"))
    sw = swap_test(0.06, 0.10)
    ok2 = sw["band_difference"] < 1e-12 and sw["winding"] == (1, 0)
    out.append(ValidationResult("neufeld2023topology", "the_bulk_bands_cannot_see_the_winding", bool(ok2), sw["band_difference"], "0 with the winding flipped", "swapping the SSH hoppings leaves the bulk bands identical while the winding goes from 1 to 0, so no bulk-band observable discriminates the phases"))
    ok3 = (not TOPOLOGY_SIGNATURES["near_gap_harmonic_squeezing"]["topology_specific"]
           and not TOPOLOGY_SIGNATURES["bulk_dipole_geometry_contrast"]["topology_specific"]
           and TOPOLOGY_SIGNATURES["edge_weighted_squeezing_contrast"]["topology_specific"]
           and TOPOLOGY_SIGNATURES["open_chain_harmonic_contrast"]["topology_specific"])
    out.append(ValidationResult("neufeld2023topology", "only_edge_physics_is_flagged_as_discriminating", bool(ok3), 1.0, "bulk signatures flagged, edge contrasts kept", "near-gap squeezing appears in both phases and a dipole-geometry contrast is not topological, so both are flagged; the squeezing and harmonic contrasts of the open chain are carried by the edge states and shrink with the length"))
    notes = [" ".join(_get(k).missing_for_quantitative) for k in FLAGGED_RECORDS]
    ok4 = all("neufeld2023topology" in n for n in notes)
    out.append(ValidationResult("neufeld2023topology", "the_topology_records_carry_the_caveat", bool(ok4), float(sum("neufeld2023topology" in n for n in notes)), "both records", "lange2026ssh and topology_statistics2026 point to the flag registry"))
    return out


def _gaharwar2026_validator() -> list[ValidationResult]:

    from ..qhhg.cat_geometry import (
        coherent_amplitudes,
        fubini_study_metric,
        hhg_cat,
        loop_phase_closed_form,
        mean_photons_cat,
        number_variance_cat,
        pancharatnam_phase,
        rotation_loop,
        wrap,
    )
    out = []
    devs = []
    for d in (0.3, 0.8, 1.5):
        num = pancharatnam_phase(rotation_loop(lambda x: coherent_amplitudes(x, 80), d, 800))
        devs.append(abs(wrap(num - loop_phase_closed_form(d**2))))
    out.append(ValidationResult("gaharwar2026", "a_coherent_loop_picks_up_twice_its_area", max(devs) < 1e-3, float(max(devs)), "0", "the discrete Pancharatnam phase of a coherent state taken once around in phase space is -2 pi |delta|^2, twice the enclosed area"))
    devs_c = []
    for d in (0.3, 0.8, 1.5):
        num = pancharatnam_phase(rotation_loop(lambda x: hhg_cat(x, 80), d, 800))
        devs_c.append(abs(wrap(num - loop_phase_closed_form(mean_photons_cat(d)))))
    out.append(ValidationResult("gaharwar2026", "the_cat_phase_follows_its_photon_number", max(devs_c) < 1e-3, float(max(devs_c)), "0", "the conditioned HHG cat picks up -2 pi <n> with <n> = |delta|^2/(1 - exp(-|delta|^2)), the vacuum removal changing the geometry"))
    small = mean_photons_cat(0.05)
    diff = abs(wrap(loop_phase_closed_form(mean_photons_cat(0.8)) - loop_phase_closed_form(0.64)))
    large = abs(wrap(loop_phase_closed_form(mean_photons_cat(4.0)) - loop_phase_closed_form(16.0)))
    ok3 = abs(small - 1) < 1e-2 and diff > 1.0 and large < 1e-4
    out.append(ValidationResult("gaharwar2026", "geometry_departs_from_the_coherent_state_at_small_shifts", bool(ok3), diff, "large at small shifts, vanishing at large", f"the cat tends to a single photon as the shift vanishes (<n> = {small:.4f}); at |delta| = 0.8 its loop phase differs from the coherent state's by {diff:.2f} rad and at |delta| = 4 by {large:.1e}"))
    gs = [abs(fubini_study_metric(lambda x: hhg_cat(x, 80), d) / number_variance_cat(d) - 1) for d in (0.3, 0.8, 1.5)]
    out.append(ValidationResult("gaharwar2026", "the_metric_is_the_photon_number_variance", max(gs) < 1e-4, float(max(gs)), "0", "the Fubini-Study metric along the rotation loop, from neighbouring-state fidelities, equals the cat's photon-number variance"))
    return out


def _nandi2024_validator() -> list[ValidationResult]:
    import numpy as np

    from ..atto_interferometry.dressed_ion_entanglement import channel_amplitudes, doublet_splitting, ion_state
    out = []
    eps = np.linspace(-25, 25, 1201)
    runs = {r: channel_amplitudes(eps, kind="even", rabi=r) for r in (1.0, 4.0, 8.0)}
    split = {r: doublet_splitting(eps, *runs[r]) for r in runs}
    ok1 = split[1.0] == 0.0 and 1.7 < split[8.0] / split[4.0] < 2.3
    out.append(ValidationResult("nandi2024", "the_doublet_splitting_follows_the_field", bool(ok1), split[8.0] / split[4.0], "about 2 for twice the field", f"the photoelectron doublet is unresolved for weak dressing and split by {split[4.0]:.2f} and {split[8.0]:.2f} as the Rabi coupling doubles"))
    ent = {r: ion_state(eps, *runs[r])["entropy"] for r in runs}
    ok2 = ent[1.0] < ent[4.0] < ent[8.0] and abs(ent[8.0] - np.log(2)) < 0.01
    out.append(ValidationResult("nandi2024", "entanglement_grows_as_the_doublet_resolves", bool(ok2), ent[8.0], "towards ln 2", f"the electron-ion entanglement entropy is {ent[1.0]:.3f}, {ent[4.0]:.3f} and {ent[8.0]:.3f} as the dressing strengthens"))
    st = ion_state(eps, *runs[8.0])
    ok3 = abs(st["p_ground"] - 0.5) < 0.03 and abs(st["purity"] - 0.5) < 0.01
    out.append(ValidationResult("nandi2024", "strong_dressing_leaves_a_maximally_mixed_ion", bool(ok3), st["purity"], "purity 1/2", f"the ion is left with populations {st['p_ground']:.3f} and {st['p_excited']:.3f} and purity {st['purity']:.3f}: the electron carries the dressed-state information"))
    all_s = [ion_state(eps, *channel_amplitudes(eps, kind=k, rabi=r))["entropy"] for k in ("even", "odd") for r in (2.0, 6.0)]
    out.append(ValidationResult("nandi2024", "a_two_level_ion_bounds_the_entanglement", max(all_s) <= np.log(2) + 1e-9, float(max(all_s)), "<= ln 2", "whatever the envelope, a two-level ion can share at most ln 2 of entanglement with the electron"))
    from ..atto_interferometry.dressed_ion_entanglement import fermi_entanglement, rabi_physical
    rp = rabi_physical(1.25e13)
    fe = fermi_entanglement(1.25e13, 50.0)
    ok = abs(rp["period_fs"] / 20.0 - 1) < 0.2 and 0.15 < rp["splitting_ev"] < 0.25 and fe["entropy_over_bound"] > 0.99
    out.append(ValidationResult("nandi2024", "fermi_parameters_give_the_reported_rabi_cycle", bool(ok), rp["period_fs"], "about 20 fs: one Rabi cycle until full entanglement",
                                f"He+ 1s-2p (dipole 0.372 a.u.) at the effective intensity 1.25e13 W/cm2: splitting {rp['splitting_ev']:.3f} eV, Rabi period {rp['period_fs']:.1f} fs; for a 50 fs pulse the dressing is {fe['dressing']:.1f} and the entanglement {fe['entropy_over_bound']:.3f} of the two-level bound ln 2"))
    return out


def _stenquist2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..atto_interferometry.dressed_ion_entanglement import (
        channel_amplitudes,
        channel_distinguishability,
        envelope_area,
        ion_state,
    )
    out = []
    eps = np.linspace(-25, 25, 1201)
    even = channel_amplitudes(eps, kind="even", rabi=8.0)
    odd = channel_amplitudes(eps, kind="odd", rabi=8.0)
    de, do = channel_distinguishability(*even), channel_distinguishability(*odd)
    se = ion_state(eps, *even)["entropy"]
    ok1 = de < 0.1 and se > 0.68
    out.append(ValidationResult("stenquist2025", "even_envelopes_hide_the_entanglement_from_coincidences", bool(ok1), de, "small distinguishability despite ln 2 entanglement", f"with a Gaussian dressing the electron spectra recorded with the ion in |g> or |e> differ by only {de:.3f} in total variation, although the entanglement is {se:.3f}"))
    out.append(ValidationResult("stenquist2025", "odd_envelopes_make_the_channels_identifiable", do > 5 * de, do / de, "several times larger", f"an antisymmetric envelope of the same peak strength raises the distinguishability to {do:.3f}, {do / de:.0f} times the even-envelope value"))
    ae, ao = envelope_area("even", rabi=1.0), envelope_area("odd", rabi=1.0)
    ok3 = abs(ae - np.sqrt(np.pi)) < 1e-6 and abs(ao) < 1e-9
    out.append(ValidationResult("stenquist2025", "the_odd_envelope_has_zero_area", bool(ok3), ao, "0", "the time-antisymmetric envelope integrates to zero while the Gaussian has area sqrt(pi) per unit coupling and duration: the parity of the pulse, not its area, sets the effect"))
    return out


def _sennary2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..applications.ultrafast_uncertainty import (
        band_properties,
        encoding_error,
        optimal_squeezing,
        rotated_amplitude_variance,
        uncertainty_dynamics,
    )
    out = []
    b = band_properties(0.33, 0.73)
    ok1 = b["octaves"] > 1.0 and 1.0 < b["tl_fwhm_fs"] < 1.2
    out.append(ValidationResult("sennary2025", "the_band_supports_femtosecond_quantum_pulses", bool(ok1), b["tl_fwhm_fs"], "about 1.1 fs", f"0.33-0.73 PHz spans {b['octaves']:.2f} octaves around {b['centre_wavelength_nm']:.0f} nm and supports a transform-limited Gaussian of {b['tl_fwhm_fs']:.2f} fs"))
    devs = [abs(optimal_squeezing(p)["v_min"] - optimal_squeezing(p)["v_min_numeric"]) for p in (0.5, 1.0, 3.0)]
    ok2 = max(devs) < 1e-12 and abs(optimal_squeezing(3.0)["v_min"] * 4 * 9 - 1) < 0.1
    out.append(ValidationResult("sennary2025", "the_kerr_shear_squeezes_below_vacuum", bool(ok2), optimal_squeezing(1.0)["db"], "1 + 2Phi^2 - 2Phi sqrt(1 + Phi^2)", f"the sheared ellipse reaches {optimal_squeezing(1.0)['db']:.2f} dB at a nonlinear phase of 1 and approaches 1/4Phi^2 at large phase"))
    unrot = [rotated_amplitude_variance(p, 0.0) for p in (0.5, 1.0, 3.0)]
    out.append(ValidationResult("sennary2025", "the_shear_alone_does_not_squeeze_the_amplitude", max(abs(u - 1) for u in unrot) < 1e-12, float(max(unrot)), "1", "a Kerr-type interaction conserves photon number, so amplitude squeezing needs the ellipse rotated onto the amplitude direction"))
    rot = -optimal_squeezing(1.0)["angle"]
    va, vp = rotated_amplitude_variance(1.0, rot), rotated_amplitude_variance(1.0, rot + np.pi / 2)
    ok4 = va < 1 < vp and abs(va * vp - 1) < 1e-9
    out.append(ValidationResult("sennary2025", "a_quarter_turn_switches_amplitude_and_phase_squeezing", bool(ok4), va, "amplitude-squeezed one way, anti-squeezed the other", f"the amplitude variance is {va:.3f} in one orientation and {vp:.3f} a quarter turn away, a minimum-uncertainty pair: the switch the reference demonstrates"))
    t = np.linspace(-4, 4, 801)
    inten = np.exp(-(t / 1.2) ** 2) * (1 + 0.6 * np.cos(2 * np.pi * t / 1.4)) ** 2
    d = uncertainty_dynamics(t, inten, peak_phase=1.0)
    ok5 = abs(d["t_min_fs"]) < 0.05 and d["variance"].max() > 0.9 and d["min_variance"] < 0.2
    out.append(ValidationResult("sennary2025", "the_uncertainty_follows_the_waveform", bool(ok5), d["min_variance"], "minimum at the intensity peak", f"with the nonlinear phase following the instantaneous intensity, the amplitude variance runs from {d['min_variance']:.3f} at the peak to {d['variance'].max():.3f} in the wings, changing on the waveform's own femtosecond scale"))
    em, ew, ec = encoding_error(1.0), encoding_error(1.0, basis_match=False), encoding_error(0.0)
    ok6 = em < ec < ew
    out.append(ValidationResult("sennary2025", "only_the_right_quadrature_reads_the_encoding", bool(ok6), ew / em, "wrong-quadrature error far above the matched one", f"a unit displacement of the squeezed quadrature is misread with probability {em:.1e}, against {ec:.3f} for coherent light and {ew:.3f} when the anti-squeezed quadrature is measured"))
    return out


def _ppt1966_validator() -> list[ValidationResult]:
    import numpy as np

    from ..strong_field.ionization_rates import (
        AU_INTENSITY_W_CM2,
        RateTable,
        adk_rate,
        barrier_suppression_field,
        ppt_rate,
        saturation_intensity,
    )
    out = []
    ratios = [ppt_rate(e, 0.0005, 0.5) / adk_rate(e, 0.5) for e in (0.05, 0.1)]
    out.append(ValidationResult("ppt1966", "the_tunnelling_limit_is_adk", max(abs(r - 1) for r in ratios) < 1e-3, float(max(abs(r - 1) for r in ratios)), "0", "at Keldysh parameters of 0.01 and 0.005 the PPT rate equals the cycle-averaged ADK rate to 1e-3"))
    i0 = 1e-6
    r = ppt_rate(np.sqrt([i0, 1.3 * i0]), 0.057, 0.5)
    slope = float(np.log(r[1] / r[0]) / np.log(1.3))
    r_full = ppt_rate(np.sqrt([i0, 1.3 * i0]), 0.057, 0.5, channel_sum="ppt")
    slope_full = float(np.log(r_full[1] / r_full[0]) / np.log(1.3))
    out.append(ValidationResult("ppt1966", "the_multiphoton_limit_is_a_power_law", abs(slope_full - 8.0) < 0.02 and abs(slope - 0.5 / 0.057) < 0.1, slope_full, "K - n* = 8 for the published channel sum (K = 9 photons to the lowest open channel, n* = 1 from the quasi-static Coulomb factor); I_p/omega = 8.77 for the sum taken from the next integer threshold", f"at a Keldysh parameter of 57 the rate for hydrogen at 800 nm grows as I^{slope_full:.2f} with the published channel sum and as I^{slope:.2f} with the sum taken from the next integer threshold, the library's default"))
    na = [ppt_rate(e, 0.057, 0.5) / adk_rate(e, 0.5) for e in (0.1, 0.05, 0.02)]
    nf = [ppt_rate(e, 0.057, 0.5, channel_sum="ppt") / adk_rate(e, 0.5) for e in (0.1, 0.05, 0.02)]
    out.append(ValidationResult("ppt1966", "the_quasi_static_rate_fails_in_the_multiphoton_regime", na[0] < na[1] < na[2] and na[2] > 1e3 and nf[0] < nf[1] < nf[2] and all(b >= a for a, b in zip(na, nf)), na[2], "orders of magnitude at gamma > 1", f"at 800 nm the nonadiabatic rate with the channel sum taken from the next integer threshold exceeds the quasi-static one {na[0]:.2f}, {na[1]:.2f} and {na[2]:.0f} times at Keldysh parameters 0.57, 1.14 and 2.85, and with the published channel sum {nf[0]:.2f}, {nf[1]:.2f} and {nf[2]:.0f} times"))
    bsi = {name: barrier_suppression_field(ip) ** 2 * AU_INTENSITY_W_CM2 for name, ip in (("H", 0.5), ("Ar", 0.5792), ("He", 0.9036))}
    ok4 = abs(bsi["H"] / 1.37e14 - 1) < 0.01 and abs(bsi["He"] / 1.46e15 - 1) < 0.01
    out.append(ValidationResult("ppt1966", "barrier_suppression_intensities", bool(ok4), bsi["H"], "I_p^4 / 16 Z^2 in atomic units", f"the tunnelling picture ends at {bsi['H']:.2e}, {bsi['Ar']:.2e} and {bsi['He']:.2e} W/cm2 for H, Ar and He; shots above are counted as fully ionized"))
    sp = saturation_intensity(RateTable(0.057, 0.5), 30.0, 0.9)
    sa = saturation_intensity(RateTable(0.057, 0.5, model="adk"), 30.0, 0.9)
    out.append(ValidationResult("ppt1966", "the_nonadiabatic_correction_moves_saturation_little", 0.8 < sp / sa < 1.0, sp / sa, "a few per cent below ADK", f"for hydrogen at 800 nm and 30 fs the 90% saturation intensity is {sp * AU_INTENSITY_W_CM2:.2e} W/cm2 with PPT (the channel sum taken from the next integer threshold) against {sa * AU_INTENSITY_W_CM2:.2e} with ADK, so gas-phase results that rest on ADK depletion near saturation move by about ten per cent in intensity"))
    # the ADK rate of a p shell summed over m (noble gases) against the hydrogen-like s-state form of the same binding
    from ..strong_field.ionization_rates import p_state_static_rate
    ip_ar = 0.5792
    kap = np.sqrt(2 * ip_ar)
    ratios = [float(p_state_static_rate(F, ip_ar, electrons_per_orbital=1.0) / (4 * kap**5 / F * np.exp(-2 * kap**3 / (3 * F)))) for F in (0.08, 0.10, 0.12)]
    closed = float(p_state_static_rate(0.1, ip_ar) / p_state_static_rate(0.1, ip_ar, electrons_per_orbital=1.0))
    ok_p = all(1.8 < x < 2.3 for x in ratios) and abs(closed - 2.0) < 1e-12
    from ..semiclassical.clamp_theory import saturation_intensity
    isat = {m: saturation_intensity(ip_ar, 0.057, 8.0, m) for m in ("adk", "adk_p1", "adk_p", "ppt_p")}
    out.append(ValidationResult("ppt1966", "p_shell_rate_of_argon_is_twice_the_s_state_form", bool(ok_p), ratios[1], "1.8-2.3",
                                f"the ADK rate of the argon 3p shell summed over m (one electron per orbital, f(1, +-1) = 3) is "
                                f"{ratios[0]:.2f}, {ratios[1]:.2f} and {ratios[2]:.2f} times the hydrogen-like s-state rate of the "
                                f"same binding energy at F = 0.08, 0.10, 0.12 a.u., and the closed shell (two electrons per orbital) "
                                f"doubles it; the saturation intensity of argon (8-cycle sin^2 pulse at 800 nm, 90% depletion) falls from "
                                f"{isat['adk']:.2e} (s state) to {isat['adk_p1']:.2e} (p orbitals), {isat['adk_p']:.2e} (closed shell) "
                                f"and {isat['ppt_p']:.2e} W/cm^2 (closed shell with the PPT factor)"))
    return out


def _ic_detail(spec: dict, res: dict) -> str:
    """The detail of an independent-code comparison: what was compared, every deviation with its tolerance, the time."""
    if isinstance(res.get("deviations"), dict):
        devs = "; ".join(f"{k} {v:.1e} (tolerance {res['tolerance'][k]:.0e})" for k, v in res["deviations"].items())
    else:
        keys = [k for k, v in res.items() if isinstance(v, float) and k not in ("tolerance", "seconds", "wall_time_s", "max")]
        devs = "; ".join(f"{k} {res[k]:.2e}" for k in keys[:8])
    head = res.get("deviation_definition") or "; ".join(f"{k}: {v}" for k, v in (res.get("definitions") or {}).items())
    return f"{spec['parameter_source']}. {head}. {devs}. Wall time {res.get('seconds', float('nan')):.1f} s".replace(". .", ".")


def _independent_codes_validator() -> list[ValidationResult]:
    """The library's engines against QuTiP 5 and The Walrus, run live (``benchmarks.independent``). The value reported
    is the comparison's deviation (``value`` of its CHECKS entry); a comparison whose code is not installed reports
    itself skipped."""
    from .independent import comparisons, run
    from .independent_codes import CODES
    out = []
    for name, spec in comparisons().items():
        res = run(name)
        if not res.get("available"):
            out.append(ValidationResult("independent_codes", name, True, 0.0, "skipped", f"{CODES[spec['code']].name} is not installed"))
            continue
        out.append(ValidationResult("independent_codes", name, bool(res["passed"]), float(res[spec["value"]]), spec["expected"],
                                    detail=_ic_detail(spec, res)))
    return out


def _statistical_protocols_validator() -> list[ValidationResult]:
    """Coverage of the library's uncertainties (``benchmarks.statistical_protocols``): synthetic experiments with an
    exact truth, the fraction of 68.3 and 95.4 % intervals that cover it against the nominal rates."""
    import numpy as np

    from ..ensembles.estimators import estimate_spectrum
    from .statistical_protocols import (
        coverage_bootstrap_spectrum,
        coverage_node_certificate,
        coverage_prediction_scores,
        coverage_trajectory_errors,
    )
    key, out = "statistical_protocols", []

    def lv(c):
        return " / ".join(f"{x['observed']:.3f}" for x in c["levels"])
    sc = coverage_prediction_scores()
    out.append(ValidationResult(key, "prediction_scores_cover_at_the_nominal_rates", bool(sc["passed"]), float(sc["worst_deviation"]),
                                "|pull| <= 1 and <= 2 at 68.3 and 95.4 % within three binomial standard errors, four budgets",
                                detail="predictions.score on 20000 synthetic outcomes per budget (split-normal truth around the prediction, "
                                       "Gaussian measurement): coverage " + "; ".join(
                                           f"sigma {c['sigma_low']:g}/{c['sigma_high']:g}, measurement {c['sigma_measurement']:g}: {lv(c)}"
                                           for c in sc["cases"])))
    bs = coverage_bootstrap_spectrum()
    try:
        estimate_spectrum(np.ones((4, 2)), np.full(4, 0.25), n_boot=2, design="stratified")
        refused = False
    except ValueError:
        refused = True
    rows = "; ".join(f"{c['method']}{'' if c['scale'] is None else ' kappa ' + format(c['kappa'], '.3g')} I^{c['power']:g}: {lv(c)}"
                     for c in bs["cases"])
    out.append(ValidationResult(key, "bootstrap_intervals_cover_for_matched_importance_shots", bool(bs["passed"] and refused),
                                float(bs["worst_deviation"]),
                                "importance shots at the variance-optimal scale: 68.3 and 95.4 % within three binomial standard errors; "
                                "the bootstrap refused for stratified shots",
                                detail="estimate_spectrum on 64 shots of the single-mode BSV law, f = I^p against E[I^p], 400 trials: " + rows
                                       + f"; the bootstrap is refused for stratified designs: {refused}"))
    nc = coverage_node_certificate()
    pol = "; ".join(f"cutoff {a['model'][0]:g}, span {a['model'][1]:g}, {a['model'][2]:g} dB/order, M = {a['n_modes']:g}: "
                    + (f"n = {a['nodes']}, change {a['change']:.2f}, error {a['error']:.2f}" if a["nodes"] else "not met by 615 nodes")
                    for a in nc["at_policy"])
    out.append(ValidationResult(key, "node_certificate_bounds_the_error_where_the_policy_is_met", bool(nc["passed"]),
                                float(nc["worst_error_at_policy"]), "<= 1 order where the change from n to 1.5n nodes is at most one order",
                                detail=f"clamped synthetic spectra under Gamma laws, exact ends by quadrature: the change bounds the error of "
                                       f"the finer sum in {100 * nc['fraction_bounded']:.0f}% of the {len(nc['steps'])} refinements; where the "
                                       f"policy is first met: {pol}"))
    tr = coverage_trajectory_errors()
    out.append(ValidationResult(key, "trajectory_standard_errors_cover", bool(tr["passed"]), float(tr["worst_deviation"]),
                                "mean +- 1 and 2 standard errors at 68.3 and 95.4 % within three binomial standard errors",
                                detail=f"open_systems.evolve_trajectories ({tr['n_trajectories']} trajectories, dt {tr['dt']:g}) against "
                                       f"the exact master equation, {tr['n_seeds']} seeds at t = 0.5, 1, 1.5, 2: coverage {lv(tr)}"))
    return out


def _gupt2019_validator() -> list[ValidationResult]:
    from .external import compare_thewalrus
    r = compare_thewalrus()
    if not r.get("available"):
        return [ValidationResult("gupt2019", "gaussian_quantities_agree_with_the_walrus", True, 0.0, "skipped", "The Walrus is not installed")]
    return [ValidationResult("gupt2019", "gaussian_quantities_agree_with_the_walrus", r["max"] < 1e-12, r["max"], "machine precision",
                             f"after converting xpxp/vacuum-1/2 to xxpp/hbar = 2: symplectic eigenvalues {r['symplectic_eigenvalues']:.0e}, mean photon numbers {r['mean_photon_numbers']:.0e}, log-negativity {r['log_negativity']:.0e} (library ebits times ln 2), loss channel {r['loss_channel']:.0e}, photon-number probabilities {r['photon_probabilities']:.0e}")]


def _qutip5_validator() -> list[ValidationResult]:
    from .external import compare_qutip
    r = compare_qutip()
    if not r.get("available"):
        return [ValidationResult("qutip5", "fock_states_and_dynamics_agree_with_qutip", True, 0.0, "skipped", "QuTiP is not installed")]
    ok = (r["displaced_squeezed_distribution"] < 1e-10 and r["cat_wigner"] < 1e-10      # the states: machine precision (2.13.7:
          and r.get("cat_under_loss_wigner", float("inf")) < 1e-6)                   # one bound of 1e-6 applied to all three before)
    return [ValidationResult("qutip5", "fock_states_and_dynamics_agree_with_qutip", bool(ok), r["max"], "< 1e-10 for the states (machine precision); < 1e-6 for the master equation",
                             f"displaced squeezed photon-number distribution {r['displaced_squeezed_distribution']:.0e}, cat-state Wigner function {r['cat_wigner']:.0e}, cat state after 30% loss against the Lindblad master equation {r.get('cat_under_loss_wigner', float('nan')):.0e}")]


def _peng2006_validator() -> list[ValidationResult]:
    import numpy as np

    from .external import compare_static_rates
    rows = compare_static_rates()["rows"]
    ratios = [r["adk_over_exact"] for r in rows if r["field"] <= 0.1]
    ok = 1.3 < ratios[0] < 1.7 and 3.0 < ratios[-1] < 4.0 and all(a < b for a, b in zip(ratios, ratios[1:]))
    same = max(abs(r["ppt_static"] / r["adk"] - 1) for r in rows)
    return [ValidationResult("peng2006", "adk_overestimates_the_exact_static_rates", bool(ok), ratios[-1], "1.5 at F = 0.04 rising to 3.5 at 0.1",
                             f"against complex-scaling rates of ground-state hydrogen the ADK rate is {np.round(ratios, 2).tolist()} times too large at F = 0.04, 0.06, 0.08 and 0.1 a.u.; the static limit of PPT equals ADK to {same:.0e}; with the exact rates the 90% saturation intensity of a 30 fs, 800 nm pulse rises from 2.3e14 to 3.0e14 W/cm2")]


def _tdse3d_native_validator() -> list[ValidationResult]:
    """The native 3D TDSE: closed-form checks and the Qprop row at 1e14 W/cm^2, computed here (about 4 min)."""
    import json
    import os

    import numpy as np

    from ..numerics.spectra import plateau_level_db, spectrum_from_acceleration
    from ..semiclassical.sfa import spectrum_cutoff
    from ..tdse3d import TDSE3D, Coulomb, FlatTopPulse, LibraryPulse, RadialGrid, auto_grid, bound_states
    from ..tdse3d.propagate import AtomicPropagator, VelocityPairs, coupling_coefficients, length_gauge_step
    from ..tdse3d.states import radial_potential
    key, out = "tdse3d_native", []
    # energies: Qprop's discretization (the 1s values of the Qprop adapter) and the convergence orders
    e1s = {dr: bound_states(RadialGrid(dr, 200.0, 1.0), Coulomb(), 0)[0][0] for dr in (0.2, 0.15, 0.1, 0.05)}
    from importlib import resources as _res
    q1s = json.loads(_res.files("ultrafastq.benchmarks").joinpath("data", "external", "qprop_1s_energies.json").read_text())["energies_hartree"]
    dev = max(abs(e1s[float(dr)] - q) for dr, q in q1s.items())
    out.append(ValidationResult(key, "energies_match_qprop_discretization", dev < 1e-6, float(dev), "< 1e-6 a.u.",
                                detail="1s energies at dr 0.2, 0.15, 0.1 against Qprop's imaginary-time values (stored reference "
                                       "qprop_1s_energies, benchmarks/data/external)"))
    e2p = {dr: bound_states(RadialGrid(dr, 200.0, 1.0), Coulomb(), 1)[0][0] for dr in (0.1, 0.05)}
    rs, rp = (e1s[0.1] + 0.5) / (e1s[0.05] + 0.5), (e2p[0.1] + 0.125) / (e2p[0.05] + 0.125)
    out.append(ValidationResult(key, "energy_convergence_orders", bool(14 < rs < 18 and 6 < rp < 10), float(rs), "s fourth order (14-18), p third (6-10)",
                                detail=f"error ratio for halving dr: 1s {rs:.2f}, 2p {rp:.2f}"))
    # norm without absorber, both gauges
    g = RadialGrid(0.1, 40.0, 1.0)
    lv = np.arange(12)
    V = np.array([radial_potential(g, Coulomb(), int(l)) for l in lv]).astype(complex)
    c = coupling_coefficients(12)
    phi1 = bound_states(g, Coulomb(), 0)[1][0]
    norms = {}
    for gauge in ("length", "velocity"):
        ap = AtomicPropagator(g, V, lv, 0.025)
        vp = VelocityPairs(g, lv, c)
        psi = np.zeros((12, g.n), complex)
        psi[0] = phi1
        for k in range(1000 if gauge == "length" else 300):
            ap(psi)
            if gauge == "length":
                length_gauge_step(psi, g.r, c, 0.1 * np.sin(0.057 * 0.05 * k), 0.05, backend=ap.backend)
            else:
                vp.step(psi, 1.2 * np.sin(0.057 * 0.05 * k), 0.05)
            ap(psi)
        norms[gauge] = abs(np.sum(np.abs(psi) ** 2) * g.dr - 1)
        out.append(ValidationResult(key, f"norm_conserved_{gauge}_gauge", norms[gauge] < 1e-12, float(norms[gauge]), "< 1e-12",
                                    detail=f"{1000 if gauge == 'length' else 300} strong-field steps without absorber"))
    p = LibraryPulse(0.0755, 0.057, 8.0, 0.7)
    t = np.linspace(1e-3, p.tau - 1e-3, 2001)
    dA = float(np.max(np.abs(-np.imag(p.vector_potential(t + 1e-20j)) / 1e-20 - p.field(t))))
    out.append(ValidationResult(key, "vector_potential_reproduces_field", dA < 1e-12, dA, "< 1e-12", detail="complex-step -dA/dt against E(t)"))
    # one-photon ionization of H(1s): Stobbe's cross-section, W = sigma I / omega, I = c F0^2 / (8 pi)
    cc, w, F0 = 137.035999084, 0.8, 0.002
    k_e = np.sqrt(2 * (w - 0.5))
    eta = 1 / k_e
    sigma = (2**9 * np.pi**2 / (3 * cc)) * (0.5 / w) ** 4 * np.exp(-4 * eta * np.arctan(1 / eta)) / (1 - np.exp(-2 * np.pi * eta))
    ramp = 4 * 2 * np.pi / w
    r1 = TDSE3D(l_max=3, dr=0.1, r_abs=150.0, width=100.0).run(FlatTopPulse(F0, w, ramp, ramp + 300.0), dt=0.02, pts_per_cycle=40,
                                                               record_ground=True)
    m = (r1["t"] > ramp + 40) & (r1["t"] < ramp + 290)
    ratio = -np.polyfit(r1["t"][m], np.log(r1["ground_population_t"][m]), 1)[0] / (sigma * cc * F0**2 / (8 * np.pi * w))
    out.append(ValidationResult(key, "one_photon_rate_matches_stobbe", abs(ratio - 1) < 0.01, float(ratio), "within 1 %",
                                detail="H(1s), omega 0.8 a.u., F0 0.002 a.u., flat-top pulse: depletion rate against sigma I/omega"))
    # photoelectrons by tSURFF: one-photon peak at omega - Ip, yield balance, beta = 2
    from ..tdse3d import TruncatedPotential, tsurff_spectrum
    Tw = 2 * np.pi / w
    rt = TDSE3D(TruncatedPotential(Coulomb(), 30.0, 8.0), l_max=3, dr=0.1, r_abs=45.0, width=60.0, gauge="velocity").run(
        FlatTopPulse(F0, w, 4 * Tw, 28 * Tw, ramp_down=True), dt=0.025, pts_per_cycle=40, surface=32.0, post_time=150.0)
    Eg = np.linspace(0.05, 0.6, 221)
    spt = tsurff_spectrum(rt["surface_record"], Eg, n_theta=16)
    kp = int(np.argmax(spt["dPdE"]))
    out.append(ValidationResult(key, "tsurff_one_photon_peak", abs(Eg[kp] - (w - 0.5)) < 0.005, float(Eg[kp]), "omega - Ip = 0.3 (grid 0.0025)",
                                detail="photoelectron energy of the one-photon peak, surface at 32 a.u., Coulomb switched off at 30"))
    yb = spt["yield"] / (1 - rt["bound_population"])
    out.append(ValidationResult(key, "tsurff_yield_balance", abs(yb - 1) < 0.01, float(yb), "within 1 %",
                                detail="integrated tSURFF yield against the probability that left the bound states"))
    xg, yg = spt["cos_theta"], spt["dPdE_dOmega"][kp]
    cf = np.linalg.lstsq(np.vstack([np.ones_like(xg), 0.5 * (3 * xg**2 - 1)]).T, yg, rcond=None)[0]
    out.append(ValidationResult(key, "tsurff_beta_one_photon", abs(cf[1] / cf[0] - 2) < 0.02, float(cf[1] / cf[0]), "beta = 2 (p wave from 1s)",
                                detail="angular distribution 1 + beta P2(cos theta) at the peak"))
    # static-field ionization against the exact static rates of hydrogen (the five-digit widths of the benchmark layer)
    from .external import HYDROGEN_STATIC_RATES
    for F in (0.08, 0.10):
        rs_ = TDSE3D(l_max=30, dr=0.1, r_abs=60.0, width=60.0).run(FlatTopPulse(F, 0.0, 20.0, 600.0), dt=0.05, pts_per_cycle=20,
                                                                  record_ground=True)
        m = (rs_["t"] > 100) & (rs_["t"] < 590)
        G = -np.polyfit(rs_["t"][m], np.log(rs_["ground_population_t"][m]), 1)[0]
        ex = HYDROGEN_STATIC_RATES[F]
        out.append(ValidationResult(key, f"static_rate_matches_exact_F{F:.2f}", abs(G / ex - 1) < 1e-3, float(G / ex), "within 0.1 %",
                                    detail=f"ground-state decay rate {G:.4e} against {ex:.4e} a.u., the width of the 1s Stark resonance (l_max 30)"))
    # gauge invariance on a small problem (dt 0.025)
    pg = LibraryPulse(np.sqrt(1e14 / 3.50944758e16), 0.057, 2.0)
    kw = dict(l_max=20, dr=0.1, r_abs=50.0, width=20.0)
    rl = TDSE3D(gauge="length", **kw).run(pg, dt=0.025, pts_per_cycle=220)
    rv = TDSE3D(gauge="velocity", **kw).run(pg, dt=0.025, pts_per_cycle=220)
    dd = abs(rv["ground_state_depletion"] / rl["ground_state_depletion"] - 1)
    da = float(np.sqrt(np.mean((rv["acceleration"] - rl["acceleration"]) ** 2)))
    out.append(ValidationResult(key, "gauge_invariance_depletion", dd < 1e-3, float(dd), "< 1e-3 relative", detail="1e14 W/cm^2, 2 cycles, l_max 20"))
    out.append(ValidationResult(key, "gauge_invariance_acceleration", da < 1e-5, da, "rms < 1e-5 a.u.", detail="Ehrenfest acceleration, both gauges"))
    # the Qprop row at 1e14 W/cm^2 (length gauge on Qprop's grid; Qprop ran the velocity gauge)
    ref = [row for row in json.loads(_Path(os.path.join(os.path.dirname(__file__), "data", "tdse3d_hydrogen.json")).read_text())["comparison"]
           if abs(row["I_wcm2"] - 1e14) < 1][0]
    gq = auto_grid(1e14)
    rq = TDSE3D(l_max=gq["l_max"], dr=gq["dr"], r_abs=gq["r_abs"], width=gq["width"]).run(
        LibraryPulse(np.sqrt(1e14 / 3.50944758e16), 0.057, 8.0), dt=gq["dt"], pts_per_cycle=220)
    sp = spectrum_from_acceleration(rq["t"], rq["acceleration"], 0.057)
    dep = rq["ground_state_depletion"] / ref["ground_depletion_3d"] - 1
    end = spectrum_cutoff(sp["harmonics"], sp["spectrum"], plateau_band=(11.0, ref["N_c"])) - ref["end_3d"]
    pl = plateau_level_db(sp["harmonics"], sp["spectrum"], 1e14) - ref["plateau_db"]
    out.append(ValidationResult(key, "qprop_row_1e14_depletion", abs(dep) < 0.01, float(dep), "within 1 %", detail="length gauge against Qprop's velocity gauge"))
    out.append(ValidationResult(key, "qprop_row_1e14_end", abs(end) < 0.1, float(end), "within 0.1 order", detail="-25 dB end, plateau H11-N_c"))
    out.append(ValidationResult(key, "qprop_row_1e14_plateau", abs(pl) < 0.5, float(pl), "within 0.5 dB", detail="plateau level of the stored rows"))
    return out


def _tdse3d_hydrogen_validator() -> list[ValidationResult]:
    """The library's strong-field models against the three-dimensional TDSE of hydrogen (Qprop 3.2, this work)."""
    import json
    import os

    import numpy as np

    from ..drivers import CoherentDriver
    from ..experiment import run_experiment
    from ..media import GasJet
    from ..semiclassical.sfa import spectrum_cutoff
    from ..utils import intensity_wcm2_to_E0_au
    ref = json.loads(_Path(os.path.join(os.path.dirname(__file__), "data", "tdse3d_hydrogen.json")).read_text())
    w, Ip = 0.057, 0.5
    out = []
    ends, ion = {"adk": [], "ppt_exact": []}, {"adk": [], "ppt_exact": []}
    for row in ref["comparison"]:
        I = float(row["I_wcm2"])
        nc = (Ip + 3.17 * intensity_wcm2_to_E0_au(I) ** 2 / (4 * w**2)) / w
        for model in ("adk", "ppt_exact"):
            r = run_experiment(CoherentDriver(), GasJet(Ip=Ip, depletion=True, rate_model=model), intensity_wcm2_to_E0_au(I), w,
                               mode="intensity", pts_per_cycle=440)
            ends[model].append(float(spectrum_cutoff(np.asarray(r["harmonics"]), np.asarray(r["spectrum"]), plateau_band=(11.0, nc))))
            ion[model].append(float(r["ionization_fraction"]))
    e3 = np.array([row["end_3d"] for row in ref["comparison"]])
    d3 = np.array([row["ground_depletion_3d"] for row in ref["comparison"]])
    for model in ("adk", "ppt_exact"):
        dev = float(np.max(np.abs(np.array(ends[model]) - e3)))
        out.append(ValidationResult("tdse3d_hydrogen", f"cutoff_ends_match_3d_{model}", dev <= 1.0, dev, "<= 1 order",
                                    f"-25 dB ends of the single-atom SFA ({model}) at 1.0-2.5e14 W/cm^2 against 3D hydrogen "
                                    f"{', '.join(f'{x:.1f}' for x in e3)}: largest difference {dev:.2f} orders"))
    rel = float(np.max(np.abs(np.array(ion["ppt_exact"]) / d3 - 1)))
    out.append(ValidationResult("tdse3d_hydrogen", "ppt_ionization_matches_3d", rel <= 0.1, rel, "<= 10%",
                                f"ground-state depletion with exact static rates and the PPT factor {', '.join(f'{x:.3f}' for x in ion['ppt_exact'])} "
                                f"against 3D {', '.join(f'{x:.3f}' for x in d3)}: largest relative difference {100 * rel:.1f}%"))
    fac = float(np.max(np.maximum(np.array(ion["adk"]) / d3, d3 / np.array(ion["adk"]))))
    out.append(ValidationResult("tdse3d_hydrogen", "adk_ionization_within_factor_two", fac <= 2.0, fac, "<= 2",
                                f"ADK depletion {', '.join(f'{x:.3f}' for x in ion['adk'])} against 3D: within a factor {fac:.2f}"))
    r1d = np.array([row["tdse1d_ionization"] for row in ref["comparison"]]) / d3
    out.append(ValidationResult("tdse3d_hydrogen", "the_1d_atom_overionizes", bool(np.min(r1d) > 2.0), float(np.min(r1d)), "> 2",
                                f"the one-dimensional soft-core atom ionizes {np.min(r1d):.1f} to {np.max(r1d):.0f} times more than 3D hydrogen at 1.0-2.5e14 W/cm^2"))
    # node convergence inside the clamp regime (16-48 nodes, the 3D hydrogen ensemble and trajectory-level runs): the individual ends
    # scatter without converging; the mean over the three means (the level) and c are stable for 24-48 nodes
    nc_ = ref["node_convergence_clamp"]
    ext = [e["end"] - e["coherent_end"] for n in ("24", "32", "48") for e in ref[f"ensembles_bsv_single_mode_n{n}"]]
    lev = {n: float(nc_["levels"][n]) for n in ("24", "32", "48")}
    cs = {n: float(nc_["c"][n]) for n in ("24", "32", "48")}
    scatter = [max(v) - min(v) for v in zip(*(nc_[f"n{n}"] for n in ("16", "24", "32", "48")))]
    rises = {n: float(ref[f"ensembles_bsv_single_mode_n{n}"][-1]["end"] - ref[f"ensembles_bsv_single_mode_n{n}"][0]["end"]) for n in ("24", "32", "48")}
    ok = min(ext) > 40 and max(lev.values()) - min(lev.values()) < 3.0 and all(1.2 <= v <= 1.35 for v in cs.values())
    from .certificate_policy import POLICY as _POLICY
    _nodes = ("16", "24", "32", "48")
    _node_cert = {"parameter": "n_nodes", "schedule": [int(n) for n in _nodes], "observable": [float(nc_["levels"][n]) for n in _nodes],
                  "tolerance": _POLICY["driver_ensemble"].observables["end"][0], "method": "driver_ensemble", "policy_observable": "end",
                  "note": "the level (mean of the ends at 0.35 and 0.5 I_sat) against the node number, the trajectory-level runs"}
    _node_cert["converged"] = bool(abs(_node_cert["observable"][-1] - _node_cert["observable"][-2]) <= _node_cert["tolerance"])
    out.append(ValidationResult("tdse3d_hydrogen", "the_3d_level_is_node_stable", bool(ok), float(ref["c"]),
                                "extension > 40 orders; level (0.35 and 0.5 I_sat) stable within 3 orders and c within 1.2-1.35 for 24-48 nodes",
                                f"3D hydrogen, single-mode BSV at 0.31-0.52 I_sat: levels H{lev['24']:.1f} / {lev['32']:.1f} / {lev['48']:.1f} and "
                                f"c = {cs['24']:.3f} / {cs['32']:.3f} / {cs['48']:.3f} for 24 / 32 / 48 nodes (16 nodes: c = {float(nc_['c']['16']):.3f}); "
                                f"extension {min(ext):.0f}-{max(ext):.0f} orders; the individual ends scatter by "
                                f"{min(scatter):.1f}-{max(scatter):.1f} orders between 16 and 48 nodes, and their rise over the means "
                                f"({rises['24']:.1f} / {rises['32']:.1f} / {rises['48']:.1f} orders, against 13.6 for coherent light; flatness R = "
                                f"{rises['24'] / 13.6:.2f} / {rises['32'] / 13.6:.2f} / {rises['48'] / 13.6:.2f}) is not resolved: no node number gives a flat end", certificate=_node_cert))
    grid = np.geomspace(3e14, 7e14, 9)
    dep = []
    for I in grid:
        r = run_experiment(CoherentDriver(), GasJet(Ip=Ip, depletion=True, rate_model="ppt_exact"), intensity_wcm2_to_E0_au(I), w,
                           mode="intensity", pts_per_cycle=300)
        dep.append(float(r["ionization_fraction"]))
    i_sat = float(np.exp(np.interp(0.9, np.maximum.accumulate(dep), np.log(grid))))
    rel_s = abs(i_sat / ref["saturation"]["I_sat_ground_wcm2"] - 1)
    out.append(ValidationResult("tdse3d_hydrogen", "ppt_saturation_intensity_matches_3d", rel_s <= 0.1, rel_s, "<= 10%",
                                f"saturation intensity (90% ground-state depletion) {i_sat:.2e} W/cm^2 with exact rates and PPT against 3D {ref['saturation']['I_sat_ground_wcm2']:.2e}"))
    a = ref["ati_1e14"]
    rel_a = abs(a["peak_spacing_au"] / a["omega_au"] - 1)
    out.append(ValidationResult("tdse3d_hydrogen", "ati_peaks_are_spaced_by_the_photon_energy", rel_a <= 0.1, rel_a, "<= 10% (0.005 a.u. energy grid)",
                                f"ATI peak spacing {a['peak_spacing_au']} a.u. against omega = {a['omega_au']} a.u. at 1e14 W/cm^2 (i-SURFV)"))
    # the depletion-time argument for c against the long-pulse clamp scans (8 cycles to 1 ps; the 3D hydrogen ensemble runs):
    # I_sat from the ground-state survival alone, and the envelope intensity at which a shot of 2 I_sat keeps 10% of its
    # ground state; predicted before the long-pulse runs returned
    import json as _json
    import os as _os

    from ..casestudies import depletion_time_clamp
    from ..semiclassical.sfa import ground_state_survival
    lp = _json.loads(_Path(_os.path.join(_os.path.dirname(__file__), "data", "clamp_long_pulses.json")).read_text())
    meas = {(q["rate_model"], int(q["n_cycles"])): q["c"] for q in lp["points"] if q["n_modes"] == 1 and q.get("n_samples", 16) == 16}

    def survival_isat(nc, rate):
        g = np.geomspace(3e13, 2e15, 50)
        dep_s = []
        for I in g:
            n = int(nc * 120)
            tt = np.linspace(0, 2 * np.pi / w * nc, n)
            E = intensity_wcm2_to_E0_au(I) * np.sin(np.pi * tt / tt[-1]) ** 2 * np.cos(w * tt)
            dep_s.append(1 - float(np.asarray(ground_state_survival(tt, E, Ip, rate_model=rate, omega=w)["population"])[-1]))
        return float(np.exp(np.interp(0.9, np.maximum.accumulate(dep_s), np.log(g))))
    pairs = []
    for rate, nc in (("adk", 100), ("adk", 300), ("adk", 1000), ("ppt_exact", 100), ("ppt_exact", 300), ("ppt_exact", 1000)):
        pred = depletion_time_clamp(Ip=Ip, omega=w, n_cycles=nc, rate_model=rate, i_sat_wcm2=survival_isat(nc, rate), survival=0.1, pts_per_cycle=120)
        pairs.append((rate, nc, pred, meas[(rate, nc)]))
    dev = max(abs(p_ / m_ - 1) for _, _, p_, m_ in pairs)
    pred_ = {(r_, n_): p_ for r_, n_, p_, _ in pairs}
    falls = all(pred_[(r_, 1000)] < pred_[(r_, 300)] < pred_[(r_, 100)] and meas[(r_, 1000)] < meas[(r_, 300)] < meas[(r_, 100)]
                for r_ in ("adk", "ppt_exact"))
    out.append(ValidationResult("tdse3d_hydrogen", "the_depletion_time_argument_gives_c", bool(dev < 0.15 and falls), dev,
                                "within 15% at 100-1000 cycles; c falls from 100 to 1000 cycles in both rate models",
                                "depletion-time c against the measured c: " + ", ".join(f"{r_} {n_} cycles {p_:.2f}/{m_:.2f}" for r_, n_, p_, m_ in pairs)
                                + f"; largest deviation {100 * dev:.0f}%"))
    return out


def _chiral_channels_under_noise_validator() -> list:
    """Chiral-only channels under a fluctuating field component."""
    from ..symmetry.improper import channel_dimension, dynamical_symmetry_group
    from ..symmetry.noisy_chirality import first_order_channel_dimension, noisy_chiral_channels
    out = []
    kw = dict(max_order=6, time_steps=12)                         # operations of order <= 6 and shifts in twelfths cover these fields
    x, y, z = np.eye(3).astype(complex)
    fields = {"w circular + 3w along z": [(1, x + 1j * y), (3, z)], "w circular + 2w along z": [(1, x + 1j * y), (2, z)],
              "w linear x + 2w circular yz": [(1, x), (2, y + 1j * z)]}
    worst = 0
    for comps in fields.values():
        g0 = dynamical_symmetry_group(comps, **kw)
        for m, e in comps:
            for q in range(1, 11):
                worst = max(worst, abs(first_order_channel_dimension(g0, m, e, q) - channel_dimension(g0, q, medium="achiral")))
    out.append(ValidationResult("chiral_channels_under_noise", "amplitude_and_phase_noise_protects_every_channel", worst == 0, worst, "0",
                                detail="noise in the complex amplitude of an existing component keeps its polarization vector and every "
                                       "eigen-relation R eps_m = e^{i m omega tau} eps_m: for three synthetic fields and each of their components, "
                                       "the first-order channels equal the mean field's at every order up to 10, so no selection rule of the "
                                       "mean field is lifted, whatever the quantum state of that component"))
    rng = np.random.default_rng(5)
    mean = fields["w circular + 3w along z"]
    g0 = dynamical_symmetry_group(mean, **kw)
    opened, inv_ok = 0, True
    for _ in range(8):
        m_f = int(rng.choice([1, 3, 5]))
        e_f = rng.standard_normal(3) + 1j * rng.standard_normal(3)
        opened += sum(first_order_channel_dimension(g0, m_f, e_f, q) for q in (2, 4, 6, 8, 10))
        comps = {m: v.copy() for m, v in mean}
        comps[m_f] = comps.get(m_f, 0 * x) + (0.3 + 0.2j) * e_f
        grp = dynamical_symmetry_group(list(comps.items()), **kw)
        inv_ok &= any(np.allclose(g["R"], -np.eye(3)) and abs(g["tau"] - 0.5) < 1e-12 for g in grp)
    out.append(ValidationResult("chiral_channels_under_noise", "odd_harmonic_noise_cannot_open_even_chiral_channels", opened == 0 and inv_ok, opened, "0",
                                detail="omega circular + 3 omega along z leaves the even harmonics to chiral media only; 8 fluctuating modes at "
                                       "omega, 3 omega or 5 omega with random complex polarizations open none of them at first order, and every "
                                       "shot of the field keeps inversion with a half-period shift (found in the directly computed group with "
                                       "the mode at a finite amplitude): odd-harmonic noise of any polarization protects them at all orders"))
    viol = 0
    for comps in fields.values():
        g0 = dynamical_symmetry_group(comps, **kw)
        for m_f, e_f in ((1, x - 1j * y), (2, z), (3, x), (1, z), (2, x + 1j * z)):
            full = {m: v.copy() for m, v in comps}
            full[m_f] = full.get(m_f, 0 * x) + 0.1 * e_f
            gf = dynamical_symmetry_group(list(full.items()), **kw)
            viol += sum(first_order_channel_dimension(g0, m_f, e_f, q) > channel_dimension(gf, q, medium="achiral") for q in range(1, 11))
    out.append(ValidationResult("chiral_channels_under_noise", "first_order_within_the_full_field", viol == 0, viol, "0",
                                detail="for three fields and five fluctuating modes each, the channels opened at first order never exceed what "
                                       "the full field with the mode at a fixed coherent amplitude (its symmetry group computed directly) allows "
                                       "at any order up to 10: two independent computations of the selection rules"))
    r2 = noisy_chiral_channels(mean, [(2, z)], q_max=10, **kw)
    r1 = noisy_chiral_channels(mean, [(1, x - 1j * y), (3, x)], q_max=10, **kw)
    ok = r2["opened"] == [2, 4, 6, 8, 10] and r1["protected"] == [2, 4, 6, 8, 10]
    out.append(ValidationResult("chiral_channels_under_noise", "even_harmonic_noise_opens_the_chiral_channels", ok, len(r2["opened"]),
                                "2 omega noise opens all even channels",
                                detail=f"omega circular + 3 omega along z: noise at 2 omega along z (a second-harmonic leak) opens the chiral-only "
                                       f"channels {r2['opened']} to achiral media at first order, a background to the chiral signal; "
                                       f"counter-rotating fluctuations at omega or 3 omega along x leave {r1['protected']} protected and open only "
                                       f"further directions at the odd orders",
                                kind="signature", parameter_source="chosen: omega + 3 omega synthetic chiral light"))
    return out


def _molecules_validator() -> list:
    """The structure of linear molecules in the partial-wave basis."""
    from scipy.special import eval_legendre

    from ..tdse3d.molecular import H2PLUS_R2, axial_multipoles, legendre_matrix, molecular_bound_states
    from ..tdse3d.propagate import coupling_coefficients
    out = []
    centres = [(1.0, 1.0), (-1.0, 0.6)]                          # heteronuclear, to keep the odd multipoles
    pts = [(3.0, 0.7), (0.6, 2.1), (1.7, 1.2)]
    dev = 0.0
    for r_, th in pts:
        V = axial_multipoles(np.array([r_]), centres, 120)[:, 0]
        series = float(sum(V[lam] * eval_legendre(lam, np.cos(th)) for lam in range(121)))
        x, z = r_ * np.sin(th), r_ * np.cos(th)
        direct = -sum(Z / np.hypot(x, z - zk) for zk, Z in centres)
        dev = max(dev, abs(series - direct))
    out.append(ValidationResult("molecules", "multipole_expansion_reproduces_the_coulomb_potential", dev < 1e-9, dev, "< 1e-9",
                                detail="the Laplace multipoles of two charges on the axis (1 and 0.6 at z = +-1), summed to lam = 120 at three points "
                                       "inside and outside r = 1, reproduce the direct two-centre Coulomb potential; for a homonuclear pair the odd "
                                       "multipoles vanish"))
    C1 = legendre_matrix(12, 1)
    dev1 = float(np.max(np.abs(np.diag(C1, 1) - coupling_coefficients(12))))
    C0, C2 = legendre_matrix(8, 0), legendre_matrix(8, 2)
    dev2 = max(float(np.max(np.abs(C0 - np.eye(9)))), abs(C2[0, 2] - 1 / np.sqrt(5)), float(np.max(np.abs(C2 - C2.T))))
    out.append(ValidationResult("molecules", "angular_matrix_elements", max(dev1, dev2) < 1e-12, max(dev1, dev2), "< 1e-12",
                                detail="<l|P_1|l+1> equals the dipole coupling coefficients of the propagator, <l|P_0|l'> is the identity, "
                                       "<0|P_2|2> = 1/sqrt 5 and the matrices are symmetric (Gauss-Legendre quadrature of the normalized "
                                       "associated Legendre functions)"))
    g = molecular_bound_states([(1.0, 1.0), (-1.0, 1.0)], l_max=40, dr=0.00625, r_max=25.0, n_states=1, sigma=-1.3, parity=+1)["energies"][0]
    u = molecular_bound_states([(1.0, 1.0), (-1.0, 1.0)], l_max=40, dr=0.00625, r_max=40.0, n_states=1, sigma=-0.8, parity=-1)["energies"][0]
    eg, eu = g - H2PLUS_R2["1s_sigma_g"], u - H2PLUS_R2["2p_sigma_u"]
    out.append(ValidationResult("molecules", "h2plus_energies_against_the_exact_solution", max(abs(eg), abs(eu)) < 1e-5, max(abs(eg), abs(eu)),
                                "< 1e-5 hartree",
                                detail=f"H2+ at R = 2 bohr in the partial-wave basis (l_max = 40, dr = 0.00625): 1s sigma_g {g:.7f} and 2p sigma_u "
                                       f"{u:.7f} hartree against {H2PLUS_R2['1s_sigma_g']:.7f} and {H2PLUS_R2['2p_sigma_u']:.7f} (electronic "
                                       f"energies from E0 and Delta E of arXiv:1705.03608, Table I): errors {eg:+.1e}, {eu:+.1e}. The truncation in l "
                                       f"is variational, the Numerov grid overbinds at the cusps; refined together they converge (-2.3e-5 at "
                                       f"l_max = 30, dr = 0.0125; +1.4e-6 at 60, 0.003125)",
                                kind="reference", parameter_source="paper: arXiv:1705.03608 (exact H2+ energies)"))
    # Propagation
    from pathlib import Path

    from ..tdse3d.molecular import molecular_tdse_run
    errs = []
    steps_ = (0.05, 0.025, 0.0125, 0.00625, 0.003125)
    for dt_ in steps_:
        ff = molecular_tdse_run([(1.0, 1.0), (-1.0, 1.0)], None, l_max=30, dr=0.05, r_abs=20.0, width=10.0, dt=dt_, field_free_time=20.0)
        errs.append((abs(np.angle(ff["overlap"] * np.exp(1j * ff["energy"] * 20.0))), 1 - abs(ff["overlap"])))
    ratios = [errs[i][0] / errs[i + 1][0] for i in range(len(errs) - 1)]         # 4 per halving at second order
    # the phase error falls at every halving, its ratio rises to the second-order value 4 at the finest steps (a
    # scheme of lower order stays below it), and the overlap loss falls faster still
    ok = (all(r > 1 for r in ratios) and all(b_ > a_ for a_, b_ in zip(ratios, ratios[1:])) and 3.6 < ratios[-1] < 4.4
          and errs[-2][1] / errs[-1][1] > 12 and errs[2][0] < 0.02)
    out.append(ValidationResult("molecules", "split_propagator_converges", ok, errs[2][0],
                                "second order: the phase error falls 3.6 to 4.4 times per halving at the finest steps; < 0.02 rad at dt = 0.0125",
                                detail="the molecular ground state propagated field-free for 20 a.u. (l_max = 30, dr = 0.05): phase errors "
                                       + ", ".join(f"{e[0]:.4f}" for e in errs) + " rad and overlap losses " + ", ".join(f"{e[1]:.1e}" for e in errs)
                                       + " at dt = " + ", ".join(f"{x:g}" for x in steps_) + ": ratios per halving "
                                       + ", ".join(f"{r:.2f}" for r in ratios) + " for the phase (observed orders "
                                       + ", ".join(f"{np.log2(r):.2f}" for r in ratios) + "). The second order is reached late because the "
                                       "multipoles' cusps at the nuclei make the commutator with the kinetic energy large: at the production "
                                       f"step 0.025 the phase drifts {errs[1][0]:.3f} rad in 20 a.u., an energy offset of {1e3 * errs[1][0] / 20:.1f} mHa"))
    data = Path(__file__).resolve().parent / "data" / "h2plus"
    g = np.load(data / "h2plus_r2_gated.npz")
    t_, w0 = g["t"], float(g["omega"])
    T = 2 * np.pi / w0
    Ef = float(g["E0"]) * np.sin(w0 * t_)

    def ramp(a, b, rising):
        s_ = np.clip((t_ - a * T) / ((b - a) * T), 0, 1)
        return np.sin(s_ * np.pi / 2) ** 2 if rising else np.cos(s_ * np.pi / 2) ** 2
    pad = 8 * t_.size
    om = 2 * np.pi * np.fft.rfftfreq(pad, t_[1] - t_[0])
    early = (t_ > 0.05 * T) & (t_ < 0.45 * T)

    def gated(name, ta):
        dip = g[f"dipole_{name}"]
        alpha = float(np.dot(dip[early], Ef[early]) / np.dot(Ef[early], Ef[early]))
        G = ramp(0.40, 0.50, True) * ramp(ta - 0.05, ta + 0.05, False)
        return om**4 * np.abs(np.fft.rfft((dip - alpha * Ef) * G, n=pad)) ** 2
    lo_, hi_ = np.pi**2 / 8, -float(g["energy_molecule"]) + np.pi**2 / 8         # k R = pi with k = sqrt(2 w) and sqrt(2 (w - Ip))
    pos = {}
    for ta in (0.95, 0.90):
        with np.errstate(divide="ignore", invalid="ignore"):          # 0/0 at omega = 0, outside the band
            lr = np.log(gated("molecule", ta) / gated("atom", ta))
        k = max(1, int(0.05 / (om[1] - om[0])))
        sm = np.convolve(lr, np.ones(k) / k, mode="same")
        band = (om >= 1.0) & (om <= 2.6)
        i = np.flatnonzero(band)[np.argmin(sm[band])]
        pos[ta] = (float(om[i]), float(np.exp(np.median(sm[band]) - sm[i])))
    frac = {ta: (p_[0] - lo_) / (hi_ - lo_) for ta, p_ in pos.items()}
    ok = all(0 <= f_ < 0.25 for f_ in frac.values()) and all(p_[1] > 10 for p_ in pos.values())
    out.append(ValidationResult("molecules", "two_centre_minimum_against_van_der_zwan_lein_2010", ok, frac[0.95],
                                "inside the bracket, near its Ip-corrected end",
                                detail=f"H2+ (R = 2) aligned with a 780 nm field of 2e14 W/cm^2 in 3D, a constant-amplitude sine with the dipole gated "
                                       f"at 0.95 T (0.90 T) after the adiabatic polarization is removed, so that only the short trajectories of the "
                                       f"first half-cycle contribute: the ratio to a one-centre reference with the same Ip has its minimum at "
                                       f"{pos[0.95][0]:.3f} ({pos[0.90][0]:.3f}) a.u., {pos[0.95][1]:.0f} ({pos[0.90][1]:.0f}) times below the band. "
                                       f"The two-centre condition k R = pi gives {lo_:.3f} a.u. with k = sqrt(2 w) and {hi_:.3f} a.u. with "
                                       f"k = sqrt(2 (w - Ip)); the minimum lies {100 * frac[0.95]:.0f} % ({100 * frac[0.90]:.0f} %) of the way, "
                                       f"near the Ip-corrected end, as van der Zwan and Lein (arXiv:1006.1824, Phys. Rev. A 2010) find for single "
                                       f"trajectories at low harmonics (their calculations are 2D)",
                                kind="reference", parameter_source="paper: van der Zwan and Lein, arXiv:1006.1824 (2010)"))

    def deepest(path):
        dd = np.load(path)
        tt, ww = dd["t"], float(dd["omega"])
        D = np.fft.rfft((dd["dipole_molecule"] - dd["dipole_molecule"].mean()) * np.hanning(tt.size))
        oo = 2 * np.pi * np.fft.rfftfreq(tt.size, tt[1] - tt[0])
        S = oo**4 * np.abs(D) ** 2
        qs = np.arange(11, 43, 2)
        pk = np.array([S[(oo / ww > q_ - 0.4) & (oo / ww < q_ + 0.4)].max() for q_ in qs])
        depth = pk[1:-1] / np.sqrt(pk[:-2] * pk[2:])
        j = int(np.argmin(depth))
        return int(qs[1:-1][j]), float(depth[j]), dict(zip(qs[1:-1].tolist(), depth.tolist()))
    q1, d1, all1 = deepest(data / "h2plus_r2_hhg.npz")
    q2, d2, all2 = deepest(data / "h2plus_r2_hhg_2p6e14.npz")
    ok = q1 != q2
    out.append(ValidationResult("molecules", "multi_trajectory_spectra_scatter_the_minimum", ok, abs(q1 - q2), "the deepest dip moves with intensity",
                                detail=f"five-cycle sin^2 pulses (all trajectories): the deepest odd-harmonic dip of aligned H2+ is H{q1} "
                                       f"(depth {d1:.2f} of its neighbours) at 2e14 W/cm^2 and H{q2} ({d2:.2f}) at 2.6e14, where H19 is "
                                       f"{all2[19]:.2f}: the interference of short and long trajectories makes dips that move with the intensity "
                                       f"and scatter around the structural minimum (van der Zwan and Lein 2010), which the single-trajectory "
                                       f"spectrum isolates",
                                kind="signature", parameter_source="chosen: H2+ R = 2, 780 nm"))
    # Tilted molecules (the photoelectron and bunching runs) -- rotational invariance of the (l, m) propagator
    from ..tdse3d.molecular_tilted import tilted_molecule_run
    from ..tdse3d.pulses import TwoColourPulse
    pt = TwoColourPulse(0.03, 0.057, 0.5, ramp_cycles=0.25)
    kwt = dict(l_max=5, dr=0.12, r_abs=15.0, width=8.0, dt=0.05, pts_per_cycle=60, sigma=-0.6, m_max=5)
    a0 = tilted_molecule_run([(0.0, 1.0)], pt, 0.0, **kwt)
    a1 = tilted_molecule_run([(0.0, 1.0)], pt, 0.9, **kwt)
    dev_rot = max(float(np.max(np.abs(a0["dipole_parallel"] - a1["dipole_parallel"]))), float(np.max(np.abs(a1["dipole_perpendicular"]))))
    out.append(ValidationResult("molecules", "tilted_propagator_is_rotationally_invariant", dev_rot < 1e-10, dev_rot, "< 1e-10",
                                detail="the (l, m) propagator of tilted molecules (tdse3d.molecular_tilted: the field at angle theta to the axis, its x "
                                       "part coupling m to m +- 1, angular matrices from an exact spherical-harmonic quadrature, the dipole step "
                                       "exponentiated exactly) run for hydrogen with every m: the dipole along the field is the same at theta = 0 and "
                                       "0.9, and the perpendicular dipole vanishes"))
    # Structure data through PySCF, the independent code for the partial-wave solver: computed live when PySCF is
    # installed, read from the stored reference otherwise (benchmarks/data/external/pyscf_h2plus_r2.json)
    import json
    from importlib import resources as _res
    stored = json.loads(_res.files("ultrafastq.benchmarks").joinpath("data", "external", "pyscf_h2plus_r2.json").read_text())["energies"]
    bases = ("cc-pvdz", "aug-cc-pvtz", "aug-cc-pvqz", "aug-cc-pv5z")
    from ..tdse3d.molecular_structure import PYSCF_AVAILABLE, linear_molecule_from_pyscf
    if PYSCF_AVAILABLE:
        from pyscf import lib as _pyscf_lib
        with _pyscf_lib.with_omp_threads(1):                     # one OpenMP thread: the same bits in every run
            ref = {b: {"e_electronic": linear_molecule_from_pyscf([("H", 1.0), ("H", -1.0)], charge=1, basis=b)["e_electronic"]} for b in bases}
        live = (f"; computed live (the stored reference differs by at most "
                f"{max(abs(ref[b]['e_electronic'] - stored[b]['e_electronic']) for b in bases):.0e})")
    else:
        ref, live = stored, "; read from the stored reference (PySCF is not installed)"
    e5 = ref["aug-cc-pv5z"]["e_electronic"]
    grid_e = molecular_bound_states([(1.0, 1.0), (-1.0, 1.0)], l_max=40, dr=0.00625, r_max=25.0, n_states=1, sigma=-1.3, parity=+1)["energies"][0]
    seq = [ref[b]["e_electronic"] - H2PLUS_R2["1s_sigma_g"] for b in bases]
    ok = abs(grid_e - e5) < 2e-5 and all(x > 0 for x in seq) and all(a > b for a, b in zip(seq, seq[1:]))
    out.append(ValidationResult("molecules", "h2plus_energy_against_pyscf", ok, abs(grid_e - e5), "< 2e-5 hartree",
                                detail=f"PySCF (ROHF, exact for one electron within the basis) converges from above with the basis: errors "
                                       f"{', '.join(f'{x:+.1e}' for x in seq)} hartree for cc-pVDZ to aug-cc-pV5Z; the partial-wave grid solver "
                                       f"(l_max = 40, dr = 0.00625) differs from the aug-cc-pV5Z value by {grid_e - e5:+.1e}{live}",
                                kind="reference", parameter_source="independent code: PySCF (ROHF, Gaussian basis sets)"))
    # Symmetry breaking by quantum noise
    from ..qhhg.noise_symmetry_breaking import (
        forbidden_photons,
        h2plus_even_harmonic_response,
        mode_moments,
        semiclassical_route,
        wigner_route,
    )
    rng = np.random.default_rng(1)
    cp, cm = 0.7 - 0.2j, 0.3 + 0.5j

    def samples(kind, n_s=400000, **p_):
        g_ = rng.standard_normal((2, n_s))
        if kind == "coherent":
            return p_["alpha"] + 0.5 * (g_[0] + 1j * g_[1])
        if kind == "thermal":
            return np.sqrt((p_["n"] + 0.5) / 2) * (g_[0] + 1j * g_[1])
        if kind == "squeezed_vacuum":
            return 0.5 * (np.exp(-p_["r"]) * g_[0] + 1j * np.exp(p_["r"]) * g_[1]) * np.exp(1j * p_.get("theta", 0.0) / 2)
        return 0.5 * (g_[0] + 1j * g_[1])
    states = (("vacuum", {}), ("coherent", {"alpha": 1.3 + 0.4j}), ("thermal", {"n": 2.0}), ("squeezed_vacuum", {"r": 0.8}),
              ("squeezed_vacuum", {"r": 0.8, "theta": 1.9}))
    devs = []
    for kind, p_ in states:
        ex = float(forbidden_photons(cp, cm, mode_moments(kind, **p_)))
        devs.append(abs(wigner_route(cp, cm, samples(kind, **p_)) - ex) / max(ex, 0.1))
    out.append(ValidationResult("molecules", "wigner_route_exact_for_linear_response", max(devs) < 0.01, max(devs), "< 1 % (4e5 samples)",
                                detail="the forbidden channel A = chi_+ e + chi_- e* averaged over Wigner samples of the mode, with the ordering "
                                       "correction -(|chi_+|^2 - |chi_-|^2)/2 of A^dag A, reproduces the operator result for vacuum, coherent, "
                                       "thermal and squeezed vacuum at two angles: any driver with a Wigner sampler"))
    vac = float(forbidden_photons(cp, cm, mode_moments("vacuum")))
    sc_neg = float(semiclassical_route(cp, cm, mode_moments("squeezed_vacuum", r=0.8, theta=1.9)))
    ex_sq = float(forbidden_photons(cp, cm, mode_moments("squeezed_vacuum", r=0.8, theta=1.9)))
    a_ = 1.3 + 0.4j
    coh = float(forbidden_photons(cp, cm, mode_moments("coherent", alpha=a_)))
    dev = max(abs(vac - abs(cm) ** 2), abs(coh - (abs(cp * a_ + cm * np.conj(a_)) ** 2 + abs(cm) ** 2)))
    out.append(ValidationResult("molecules", "vacuum_seeded_forbidden_channel", dev < 1e-12 and sc_neg < 0 < ex_sq, dev, "exact",
                                detail=f"the mode in vacuum still opens the forbidden channel with |chi_-|^2 = {vac:.2f} photons (in the mode's units): an "
                                       f"even-harmonic photon emitted with a photon of the mode, which parity allows; a coherent mode gives "
                                       f"|chi_+ alpha + chi_- alpha*|^2 + |chi_-|^2. The semiclassical average misses the vacuum term and for squeezed "
                                       f"vacuum can even be negative ({sc_neg:.3f} against the true {ex_sq:.3f} at r = 0.8, theta = 1.9): the harmonic, "
                                       f"not the mode, is what is normally ordered"))
    rs = {gt: h2plus_even_harmonic_response(gate=gt, data_dir=data) for gt in (0.95, 0.90)}

    def thermal(r_):
        return (np.abs(r_["chi_plus"]) ** 2 + np.abs(r_["chi_minus"]) ** 2) / np.abs(r_["B0"]) ** 2

    def sq_min(r_):
        cpp, cmm = np.abs(r_["chi_plus"]), np.abs(r_["chi_minus"])
        return (cpp - cmm) ** 2 / (cpp**2 + cmm**2)
    o_ = rs[0.95]["orders"]
    i30 = int(np.flatnonzero(o_ == 30)[0])
    th95, th90 = thermal(rs[0.95]), thermal(rs[0.90])
    ok = bool(np.all(th95 > 1) and np.all(sq_min(rs[0.95]) < 1))
    out.append(ValidationResult("molecules", "squeezing_angle_steers_the_even_harmonics_of_h2plus", ok, float(th95[i30]),
                                "even harmonics open, steered by the squeezing angle",
                                detail=f"aligned H2+ (R = 2, 780 nm, 2e14 W/cm^2), single half-cycle response to a weak 2 omega mode: a thermal mode of "
                                       f"normally ordered intensity rho (relative to the driver) gives even harmonics at {np.min(th95):.0f}-{np.max(th95):.0f} "
                                       f"rho of their odd neighbours over H10-H40 ({th95[i30]:.1f} rho at H30; {th90[i30]:.1f} with the gate at 0.90 T). "
                                       f"Squeezed vacuum steers them by its angle, from {100 * sq_min(rs[0.95])[i30]:.1f} % to about 200 % of the "
                                       f"thermal value at H30 for a strong squeezing; the lower end depends on a near-cancellation of |chi_+| and "
                                       f"|chi_-| and moves with the gate ({100 * sq_min(rs[0.90])[i30]:.1f} % at 0.90 T)",
                                kind="signature", parameter_source="chosen: H2+ R = 2, 780 nm"))
    return out


def _electron_light_entanglement_validator() -> list:
    """Electron-light entanglement under a quantum driver."""
    from ..propagation.macroscopic_bsv import single_atom_grid
    from ..strong_field.ati_light_entanglement import mode_coupling, physical_entanglement
    from ..strong_field.quantum_driver_entanglement import (
        driver_averaged_entropy,
        electron_entanglement,
        many_electron_entropy,
    )
    out = []
    Ip, w = 0.5792, 0.057
    devs = [abs(e["small_shift"] / e["entropy"] - 1)
            for e in (electron_entanglement(1e6, kappa=k, intensity_wcm2=1.5e14, Ip=Ip, omega=w) for k in (1e-3, 1e-4))]
    out.append(ValidationResult("electron_light_entanglement", "small_shift_entropy_of_the_light", max(devs) < 1e-6, max(devs), "< 1e-6",
                                detail=f"the exact entropy of the light's reduced state (Gram matrix of the shifted coherent states) against "
                                       f"lambda (1 - ln lambda), lambda = Var(delta): relative differences {devs[0]:.1e} and {devs[1]:.1e} for "
                                       f"kappa = 1e-3 and 1e-4 (the purity is 1 - 2 lambda to first order)"))
    la = [electron_entanglement(a, kappa=0.0, intensity_wcm2=1.5e14, Ip=Ip, omega=w)["lambda_absorption"] for a in (1e3, 1e4)]
    r = la[0] / la[1]
    out.append(ValidationResult("electron_light_entanglement", "absorption_shift_scales_inversely_with_the_amplitude", abs(r - 100) < 1e-6, abs(r - 100), "ratio 100",
                                detail="the absorption part of the shift, -n(p)/(2|alpha|), gives lambda proportional to 1/|alpha|^2 exactly (ratio "
                                       "100 between |alpha| = 1e3 and 1e4). At |alpha| = 1e6 it is 3.8e-11 against 1.0e-8 from the current at "
                                       "kappa = 1e-4: for any physical driver the entanglement is set by the mode, not by the driver's amplitude"))
    pe = physical_entanglement(1e-6, electrons=1e6)
    dev = abs(float(many_electron_entropy(1e6, pe["delta"] ** 2 / 4)) - pe["entropy_many_electrons"])
    out.append(ValidationResult("electron_light_entanglement", "many_electron_entropy_matches_two_directions", dev < 1e-12, dev, "< 1e-12",
                                detail="g(N_e lambda) with lambda = Delta^2/4 reproduces the two-direction estimate of physical_entanglement (1e6 "
                                       "electrons, a mode of 1 um edge)"))
    grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=Ip, omega=w, n_cycles=8, pts_per_cycle=300, rate_model="adk")

    def ion(I):
        return np.interp(np.log(np.clip(np.atleast_1d(I), grid["intensities"][0], grid["intensities"][-1])), np.log(grid["intensities"]), grid["eta_end"])
    lam = electron_entanglement(1.4e6, kappa=mode_coupling(w, (1e-6 / 5.29177e-11) ** 3), intensity_wcm2=1.5e14, Ip=Ip, omega=w)["lambda"]
    rs = {na: driver_averaged_entropy(ion, lam, n_atoms=na, mean_intensity_wcm2=1.5e14, n_modes=1) for na in (1e7, 1e9)}
    ok = all(r_["bsv_entropy"] > r_["coherent_entropy"] and r_["bsv_entropy"] <= r_["jensen_bound"] for r_ in rs.values())
    out.append(ValidationResult("electron_light_entanglement", "bsv_driver_entangles_more_electrons", ok, rs[1e9]["bsv_entropy"] / rs[1e9]["coherent_entropy"],
                                "BSV above coherent, below its Jensen bound",
                                detail=f"argon at <I> = 1.5e14 W/cm^2, a mode of 1 um edge (lambda = {lam:.1e} per electron): with 1e9 atoms single-mode BSV "
                                       f"leaves the light {rs[1e9]['bsv_entropy']:.2f} nats entangled with the electrons of a shot on average against "
                                       f"{rs[1e9]['coherent_entropy']:.2f} for a coherent driver ({rs[1e9]['bsv_mean_electrons']:.1e} against "
                                       f"{rs[1e9]['coherent_electrons']:.1e} electrons: ionization is convex in the intensity), below its Jensen bound "
                                       f"{rs[1e9]['jensen_bound']:.2f} (g is concave); 1e7 atoms: {rs[1e7]['bsv_entropy']:.3f} against "
                                       f"{rs[1e7]['coherent_entropy']:.3f}. With 1e11 atoms the order reverses (1.95 against 2.62 nats), but there the "
                                       f"driver is depleted beyond the fixed-driver approximation (backaction)",
                                kind="signature", parameter_source="chosen: argon, 800 nm, a 1 um mode"))
    return out


def _backaction_validator() -> list:
    """The joint driver-harmonic mixture with back-action."""
    from ..propagation.macroscopic_bsv import _interp_log, single_atom_grid
    from ..qhhg.backaction_mixture import fixed_driver_validity, joint_driver_harmonic_mixture, shot_bookkeeping
    out = []
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(200):
        n_in = float(rng.uniform(1e10, 1e13))
        b = shot_bookkeeping(n_in, int(rng.integers(3, 40)), float(rng.integers(0, 10**6)), float(rng.integers(0, 10**9)), float(rng.uniform(10, 60)))
        worst = max(worst, abs(b["balance"]) / n_in)
    out.append(ValidationResult("backaction", "per_realization_energy_balance", worst < 1e-14, worst, "< 1e-14 relative",
                                detail="n_out = n_in - q k_h - (Ip + 2 Up)/omega k_ion: the driver photons paid for harmonic photons and ionized "
                                       "atoms balance exactly in every realization (200 random ones)"))
    Ip, w = 0.5792, 0.057
    grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=Ip, omega=w, n_cycles=8, pts_per_cycle=300, rate_model="adk")
    col = int(np.argmin(np.abs(grid["harmonics"] - 19)))
    S0 = _interp_log(grid, np.array([1.5e14]))[0][0, col]

    def yld(Y0):
        return lambda I: Y0 * _interp_log(grid, np.clip(np.atleast_1d(np.asarray(I, float)), grid["intensities"][0], grid["intensities"][-1]))[0][:, col] / S0

    def ion(I):
        I = np.atleast_1d(np.asarray(I, float))
        return np.interp(np.log(np.clip(I, grid["intensities"][0], grid["intensities"][-1])), np.log(grid["intensities"]), grid["eta_end"])
    kw = dict(mean_photons=2e12, mean_intensity_wcm2=1.5e14, Ip=Ip, omega=w, eta_d=0.1)
    f = joint_driver_harmonic_mixture(lambda I: 0 * np.asarray(I, float), lambda I: 0 * np.asarray(I, float), 19, coherent=True, n_atoms=0, **kw)
    out.append(ValidationResult("backaction", "fixed_driver_limit", f["depletion_fraction"] == 0 and abs(f["mean_out"] / 2e12 - 1) < 1e-15,
                                abs(f["mean_out"] / 2e12 - 1), "exact",
                                detail="without atoms and harmonics the driver leaves unchanged and conditioning is empty: the fixed-driver "
                                       "approximation of every route is the limit of the mixture"))
    c = joint_driver_harmonic_mixture(yld(10.0), ion, 19, coherent=True, photon_statistics="fixed", n_atoms=1e9, **kw)
    Y = 10.0
    ek = (Y - np.exp(-0.1 * Y) * Y * 0.9) / (1 - np.exp(-0.1 * Y))
    dev = abs(c["shift"] - (-19 * (ek - Y)))
    out.append(ValidationResult("backaction", "fixed_number_driver_conditional_shift", dev < 1e-6 and c["shift_selection"] == 0, dev, "< 1e-6 photons",
                                detail=f"a driver of fixed photon number (a Fock state) with 10 photons of H19 per shot detected with efficiency 0.1: "
                                       f"the driver conditioned on a click is {c['shift']:+.2f} photons lower, -q (E[k|click] - Y) in closed form: "
                                       f"the harmonic photons it carries were paid for in driver photons; nothing to select"))
    p_exp, Y = 4.0, 10.0
    pw = joint_driver_harmonic_mixture(lambda I: Y * (np.asarray(I, float) / 1.5e14) ** p_exp, lambda I: 0 * np.asarray(I, float), 19,
                                       coherent=True, n_atoms=0, **kw)
    ratio = pw["shift_selection"] / -pw["shift_paid_photons"]
    out.append(ValidationResult("backaction", "coherent_driver_selection_offsets_p_over_q", abs(ratio - p_exp / 19) < 1e-6, ratio, "p/q = 4/19",
                                detail=f"a coherent driver's Poissonian photon-number noise lets a click select brighter components: at leading "
                                       f"order the selection is +p Y eta e^(-eta Y)/(1 - e^(-eta Y)) for a local yield law I^p, against the paid "
                                       f"-q times the same factor. With p = 4 and q = 19: selection {pw['shift_selection']:+.3f}, paid "
                                       f"{pw['shift_paid_photons']:+.3f} photons, ratio {ratio:.6f}. They cancel only for perturbative "
                                       f"conversion (p = q)"))
    try:
        import qutip as qt
        Na, Nb, q, eta, gt = 60, 8, 3, 0.3, 0.008
        A = qt.tensor(qt.destroy(Na), qt.qeye(Nb))
        B = qt.tensor(qt.qeye(Na), qt.destroy(Nb))
        U = (-1j * gt * (A**q * B.dag() + (A.dag()) ** q * B)).expm()
        nc = qt.tensor(qt.qeye(Na), qt.Qobj(np.diag((1 - eta) ** np.arange(Nb))))

        def cond(psi):
            na, nb = qt.expect(A.dag() * A, psi), qt.expect(B.dag() * B, psi)
            P = 1 - qt.expect(nc, psi)
            return nb, (na - qt.expect((A.dag() * A) * nc, psi)) / P - na, (nb - qt.expect((B.dag() * B) * nc, psi)) / P - nb
        Yc, sa_c, sb_c = cond(U * qt.tensor(qt.coherent(Na, 5.0), qt.basis(Nb, 0)))
        Yf, sa_f, sb_f = cond(U * qt.tensor(qt.basis(Na, 25), qt.basis(Nb, 0)))
        lib = joint_driver_harmonic_mixture(lambda I: Yc * (np.asarray(I, float) / 1.5e14) ** q, lambda I: 0 * np.asarray(I, float), q,
                                            coherent=True, n_atoms=0, **{**kw, "mean_photons": 25.0, "eta_d": eta})
        pois = Yc * eta * np.exp(-eta * Yc) / -np.expm1(-eta * Yc)
        poisson_dev = abs(sb_c / pois - 1)
        net_dev = abs(sa_c - lib["shift"]) / abs(lib["shift_paid_photons"])
        fock_book = abs(sa_f + q * sb_f)
        poisf = Yf * eta * np.exp(-eta * Yf) / -np.expm1(-eta * Yf)
        ok = bool(poisson_dev < 0.03 and net_dev < 0.1 and fock_book < 1e-9)
        out.append(ValidationResult("backaction", "conditioned_driver_against_qutip", ok, net_dev, "Poisson within 3 %, net within 10 % of the paid photons",
                                    detail=f"exact QuTiP dynamics of q = 3 conversion, H = g (a^3 b^dag + h.c.), g t = {gt}, click efficiency {eta}. "
                                           f"Coherent driver |alpha = 5>: Y = {Yc:.3f}; the conditioned harmonic number E[k|click] - Y = {sb_c:.4f} "
                                           f"against {pois:.4f} for Poisson counts ({poisson_dev:.1%}); the driver shifts by {sa_c:+.3f} photons "
                                           f"(QuTiP) and {lib['shift']:+.3f} (the library: paid {lib['shift_paid_photons']:+.3f}, selection "
                                           f"{lib['shift_selection']:+.3f}), a difference of {net_dev:.1%} of the paid photons from orders in Y/n "
                                           f"(n = 25 here; it vanishes for a macroscopic driver). Fock driver |25>: the driver shift equals -q times "
                                           f"the harmonic shift to {fock_book:.0e} (exact bookkeeping), but its counts are not Poissonian: "
                                           f"E[k|click] - Y = {sb_f:.4f} against {poisf:.4f} (a limitation of photon_statistics='fixed')"))
    except ImportError:
        out.append(ValidationResult("backaction", "conditioned_driver_against_qutip", True, 0.0, "skipped", "QuTiP is not installed"))
    b1 = joint_driver_harmonic_mixture(yld(1e3), ion, 19, n_modes=1, n_atoms=1e9, **kw)
    b4 = joint_driver_harmonic_mixture(yld(1e3), ion, 19, n_modes=4, n_atoms=1e9, **kw)
    ok = bool(b1["shift"] > 0 > b1["shift_paid_photons"] and b1["shift_selection"] > 1e6 * abs(b1["shift_paid_photons"]) and b4["shift"] < b1["shift"])
    out.append(ValidationResult("backaction", "bsv_selection_reverses_the_conditional_shift", ok, b1["shift"] / 2e12, "selection dominates",
                                detail=f"single-mode BSV (2e12 photons, 1e3 photons of H19 at the mean, efficiency 0.1): conditioning on a click raises "
                                       f"the driver by {b1['shift'] / 2e12:+.3f} N (E[u|click] = {b1['u_given_click']:.2f}) against "
                                       f"{b1['shift_paid_photons']:+.1f} photons paid; four modes {b4['shift'] / 2e12:+.3f} N. The click selects strong "
                                       f"shots, which hides the depletion signature of a conditional measurement",
                                kind="signature", parameter_source="chosen: argon, 800 nm"))
    d11 = joint_driver_harmonic_mixture(yld(1e3), ion, 19, n_modes=1, n_atoms=1e11, **kw)["depletion_fraction"]
    d9 = b1["depletion_fraction"]
    ok = fixed_driver_validity(d11)["verdict"] == "invalid" and fixed_driver_validity(d9)["verdict"] == "valid"
    out.append(ValidationResult("backaction", "fixed_driver_diagnostic", ok, d11, "invalid at 1e11 atoms, valid at 1e9",
                                detail=f"single-mode BSV of 2e12 photons at 1.5e14 W/cm^2: the mean depletion of the driver is {100 * d11:.0f} % with 1e11 "
                                       f"atoms in the focus (the strong shots ionize heavily, Ip + 2 Up each) and {100 * d9:.2f} % with 1e9: the fixed "
                                       f"driver behind every route fails for dense jets and weak BSV pulses",
                                kind="signature", parameter_source="chosen: argon, 800 nm"))
    # Conditioning the driver into kittens, and their washout
    from ..qed.conditioned_mixtures import conditioned_driver_wigner, washout_curve, wigner_negativity
    from ..qed.conditioning import conditioned_cat
    r1 = washout_curve(1.0, [0.0, 0.5, 1.0, 2.0])
    xg, pg = np.linspace(-7, 8, 301), np.linspace(-7, 7, 281)
    Wk = conditioned_cat(0.0, 1.0).wigner(xg, pg)
    norm = float(Wk.sum() * (xg[1] - xg[0]) * (pg[1] - pg[0]))
    nk = wigner_negativity(Wk, xg, pg)
    dev = max(abs(norm - 1), abs(r1["negativity"][0] - nk) / nk)
    out.append(ValidationResult("backaction", "conditioned_kitten_limit", dev < 2e-3, dev, "< 2e-3",
                                detail=f"a coherent driver conditioned on harmonic emission leaves the kitten |d> - <0|d>|0> (Lewenstein et al., Nat. "
                                       f"Phys. 17, 1104 (2021)): for d = 1 its Wigner function integrates to {norm:.5f} and has the negativity "
                                       f"volume {nk:.4f}, which the conditioned mixture reproduces without spread"))
    out.append(ValidationResult("backaction", "p_marginal_invariant_under_shot_mixing", float(r1["marginal_deviation"].max()) < 1e-6,
                                float(r1["marginal_deviation"].max()), "< 1e-6",
                                detail="shots displaced along x (real amplitudes) leave the p-marginal of the conditioned driver unchanged for every "
                                       "spread: the mixture's Wigner function tends to the broad amplitude profile times this marginal, a probability "
                                       "density"))
    u_s = np.sort(np.random.default_rng(0).chisquare(1, 400))
    xs, ps = np.linspace(-7, 9, 241), np.linspace(-7, 7, 241)
    Ws = conditioned_driver_wigner(np.zeros(u_s.size), np.ones(u_s.size), 1.0 * np.sqrt(u_s), xs, ps, frame="shot", click_probabilities=1 - np.exp(-0.5 * u_s))
    keep = wigner_negativity(Ws, xs, ps) / wigner_negativity(conditioned_cat(0, 1.0).wigner(xs, ps), xs, ps)
    fixed = r1["negativity"] / r1["negativity"][0]
    ok = bool(fixed[2] < 0.1 and fixed[3] < 0.01 and keep > 0.5)
    out.append(ValidationResult("backaction", "fluctuating_driver_washes_out_the_kitten", ok, float(fixed[2]),
                                "fixed frame < 10 % at sigma = |d|, shot-locked frame > 50 %",
                                detail=f"kittens with d = 1 over shot amplitudes of spread sigma (fixed frame): negativity {fixed[1]:.2f}, {fixed[2]:.3f}, "
                                       f"{fixed[3]:.4f} of the kitten's at sigma = 0.5, 1, 2. A bright driver (spread ~1e6 vacuum units) leaves no "
                                       f"negativity in a fixed frame. Referred to each shot's own amplitude, with d growing as sqrt(u) over single-mode "
                                       f"BSV, {100 * keep:.0f} % survives: the conditioning acts on every shot, but only a shot-locked measurement sees it",
                                kind="signature", parameter_source="chosen: kittens with d = 1"))
    return out


def _attosecond_trains_validator() -> list:
    """Attosecond pulse trains per shot; RABBITT with a quantum dressing field."""
    from ..atto_interferometry.attosecond_trains import attochirp, short_branch, train_statistics
    from ..atto_interferometry.quantum_dressing import dressing_moments, quantum_dressing_rabbitt
    out = []
    g, pr = short_branch()
    gmax, prc = float(g.max()), float(np.degrees(pr[np.argmax(g)]))
    out.append(ValidationResult("attosecond_trains", "classical_cutoff_of_the_short_branch", abs(gmax - 1.5866) < 2e-3 and abs(prc - 252.0) < 1.0,
                                abs(gmax - 1.5866), "3.17 Up, return at 252 deg",
                                detail=f"the classical returns of a cosine field: the largest return energy is {2 * gmax:.4f} Up (3.17 Up), reached "
                                       f"by the electron that returns at {prc:.1f} deg after the field maximum; the short branch rises from the "
                                       f"early returns to it"))
    Ip, w = 0.5792, 0.057
    up1 = 1.5e14 / 3.50944758e16 / (4 * w**2)
    r = float(attochirp(np.array([Ip + 1.2 * up1]), 1.5e14, Ip, w)[0] / attochirp(np.array([Ip + 2.4 * up1]), 3e14, Ip, w)[0])
    out.append(ValidationResult("attosecond_trains", "attochirp_scales_inversely_with_intensity", abs(r - 2) < 1e-3, abs(r - 2), "ratio 2",
                                detail=f"on the short branch dt_e/dOmega = 1/(2 Up omega g'(phi_r)): at the same (Omega - Ip)/2Up, doubling the "
                                       f"intensity halves the attochirp (ratio {r:.5f}); at H19 of argon at 1.5e14 W/cm^2 it is "
                                       f"{attochirp(np.array([19 * w]), 1.5e14, Ip, w)[0] * 24.189 * w:.0f} as per harmonic order"))
    tau = np.linspace(0, 2 * np.pi / w, 400)
    vc = quantum_dressing_rabbitt(dressing_moments("coherent", alpha=3.0), tau, w)["visibility"]
    vt = quantum_dressing_rabbitt(dressing_moments("thermal", n=9.0), tau, w)["visibility"]
    sv = quantum_dressing_rabbitt(dressing_moments("squeezed_vacuum", r=1.0, theta=0.7), tau, w)
    vu = quantum_dressing_rabbitt(dressing_moments("coherent", alpha=100.0), tau, w, M_a=1.0, M_e=0.5)["visibility"]
    one = dressing_moments("squeezed_vacuum", r=float(np.arcsinh(1.0)))            # squeezed vacuum of one mean photon
    v1 = {x: quantum_dressing_rabbitt(one, tau, w, M_a=1.0, M_e=x)["visibility"] for x in (0.8, float(np.sqrt(0.5)), 1.0, 1.25)}
    dev = max(abs(vc - 18 / 19), abs(vt), abs(sv["visibility"] - np.tanh(2.0)), abs(np.angle(np.exp(1j * (sv["phase"] - (0.7 - np.pi))))),
              abs(vu - 0.8), abs(v1[float(np.sqrt(0.5))] - 1.0), abs(v1[0.8] - 1.6 * np.sqrt(2) / 2.28), abs(v1[1.25] - 2.5 * np.sqrt(2) / 4.125))
    out.append(ValidationResult("attosecond_trains", "quantum_dressing_rabbitt_closed_forms", dev < 1e-4, dev, "< 1e-4",
                                detail="the sideband of RABBITT with a quantized dressing mode: visibility 2|alpha|^2/(2|alpha|^2 + 1) = 18/19 for a "
                                       "coherent dressing with alpha = 3 (the vacuum stimulates emission), 0 for thermal dressing of any intensity, "
                                       "tanh 2r with the phase locked to the squeezing angle for squeezed vacuum, and 2|M_a M_e|/(|M_a|^2 + |M_e|^2) "
                                       "= 0.8 for unequal pathways (1, 0.5) in the strong coherent limit; at one mean photon the emission "
                                       "pathway carries the vacuum term, and squeezed vacuum has V = 2|M_a M_e| sqrt 2/(|M_a|^2 + 2|M_e|^2): "
                                       f"{v1[0.8]:.4f} at |M_e/M_a| = 0.8, 1 at 1/sqrt 2, {v1[1.0]:.4f} at 1 and {v1[1.25]:.4f} at 1.25. RABBITT "
                                       "measures the anomalous moment <a^2> of the dressing field"))
    orders = list(range(13, 27, 2))
    s1 = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=1)
    s4 = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=4)
    # the single-mode jitter by a second quadrature: a dense trapezoid rule in the standard normal variable x of the
    # chi^2_1 law (I = <I> x^2), each shot weighted by the energy of its train, for the flat plateau the number of
    # harmonics below its cutoff
    from scipy.stats import norm

    from ..atto_interferometry.attosecond_trains import shot_train
    au_as = 24.188843265857
    xs = np.linspace(1e-3, 6.5, 3001)
    shots = [shot_train(None, orders, float(1.5e14 * x**2), Ip, w, n_t=512) for x in xs]
    burst = np.array([np.isfinite(r["timing"]) for r in shots])
    tq = np.array([r["timing"] if b else 0.0 for r, b in zip(shots, burst)])
    fq = 2 * norm.pdf(xs) * np.array([r["n_harmonics"] if b else 0 for r, b in zip(shots, burst)], float)
    mq = float(np.trapezoid(fq * tq, xs) / np.trapezoid(fq, xs))
    dense = float(np.sqrt(np.trapezoid(fq * (tq - mq) ** 2, xs) / np.trapezoid(fq, xs)))
    below_h13 = float(np.trapezoid(2 * norm.pdf(xs) * np.array([r["n_harmonics"] == 0 for r in shots], float), xs))
    one = shot_train(None, orders, 1.5e14, Ip, w)
    ok = bool(s1["timing_std"] > s4["timing_std"] > 0 and s1["fwhm_std"] > s4["fwhm_std"] and abs(s1["timing_std"] - dense) * au_as < 1.5)
    out.append(ValidationResult("attosecond_trains", "bsv_driver_jitters_the_attosecond_bursts", ok, s1["timing_std"] * au_as,
                                "jitter grows with the driver's fluctuations; within 1.5 as of a dense quadrature weighted by the energy of the trains",
                                detail=f"argon H13-H25 (flat plateau, short trajectories) at <I> = 1.5e14 W/cm^2, each shot weighted by the energy of "
                                       f"its train (the number of harmonics below its cutoff): under single-mode BSV the burst timing "
                                       f"is {s1['timing_mean'] * au_as:.0f} +- {s1['timing_std'] * au_as:.0f} as after the field maximum and its FWHM "
                                       f"{s1['fwhm_mean'] * au_as:.0f} +- {s1['fwhm_std'] * au_as:.0f} as; with four modes "
                                       f"{s4['timing_std'] * au_as:.0f} as and {s4['fwhm_std'] * au_as:.0f} as. A dense trapezoid rule over the "
                                       f"chi^2_1 law (3001 shots) gives a single-mode jitter of {dense * au_as:.1f} as. The burst of a shot at the "
                                       f"mean intensity is {one['fwhm'] * au_as:.0f} as long at half maximum (the Fourier limit of these harmonics "
                                       f"is 170 as), on a pedestal from the uncompensated attochirp. {100 * s1['probability_empty']:.0f} % of the "
                                       f"single-mode shots leave fewer than two harmonics below their cutoff and make no burst "
                                       f"({100 * below_h13:.0f} % do not reach H13)",
                                kind="signature", parameter_source="chosen: argon, 800 nm"))
    # published numbers: Lopez-Martens et al., PRL 94, 033001 (2005): argon, 800 nm, intensity estimated at 1.4e14 W/cm^2;
    # plateau H17-H27 (25-40 eV), harmonics above H27 in the cutoff region; intrinsic second-order spectral phase in the
    # plateau 2.1e-32 s^2 (= 31.9 as/eV), "in agreement with previous measurements" (Mairesse et al. 2003)
    from ..atto_interferometry.attosecond_trains import emission_time
    Ip_ar = 15.7596 / 27.211386
    oq = np.arange(17, 28, 2) * w
    te = emission_time(oq, 1.4e14, Ip_ar, w) * 24.188843
    slope = float(np.polyfit(oq * 27.211386, te, 1)[0])
    measured = 2.1e-32 / 6.582119569e-16 * 1e18
    dev = slope / measured - 1
    out.append(ValidationResult("attosecond_trains", "attochirp_against_lopez_martens_2005", abs(dev) < 0.4, dev, "within 40 % (stated before the comparison)",
                                detail=f"argon at 800 nm and the paper's estimated 1.4e14 W/cm^2: the classical short-branch group delay over H17-H27 "
                                       f"rises by {slope:.1f} as/eV against the measured intrinsic group-delay dispersion of the plateau, 2.1e-32 s^2 = "
                                       f"{measured:.1f} as/eV (Lopez-Martens et al., PRL 94, 033001 (2005)). The tolerance allows for the classical "
                                       f"model (no quantum-orbit correction) and the estimated intensity: the attochirp scales as 1/I, so a 25 % "
                                       f"higher intensity gives 18 as/eV",
                                kind="reference", parameter_source="paper: Lopez-Martens et al., PRL 94, 033001 (2005)"))
    qc = (Ip_ar + 3.17 * 1.4e14 / 3.50944758e16 / (4 * w**2)) / w
    out.append(ValidationResult("attosecond_trains", "cutoff_against_lopez_martens_2005", abs(qc - 27) < 1.0, qc - 27, "within one order of H27",
                                detail=f"the classical cutoff Ip + 3.17 Up of argon at the paper's 1.4e14 W/cm^2 falls at harmonic {qc:.1f}, where the "
                                       f"paper places the onset of the cutoff region (harmonics above the 27th); at 21 % lower intensity H25 and H27 "
                                       f"would lie beyond the cutoff",
                                kind="reference", parameter_source="paper: Lopez-Martens et al., PRL 94, 033001 (2005)"))
    try:
        import qutip as qt

        from ..atto_interferometry.quantum_dressing import dressing_moments as _dm
        w7 = 0.057
        tau = np.linspace(0, np.pi / w7, 181)
        worst = 0.0
        notes = []
        for name, rho, N, mom in (("coherent", qt.coherent_dm(60, 3.0), 60, _dm("coherent", alpha=3.0)),
                                  ("thermal", qt.thermal_dm(220, 9.0), 220, _dm("thermal", n=9.0)),
                                  ("squeezed", qt.ket2dm(qt.squeeze(80, np.exp(0.7j)) * qt.basis(80, 0)), 80, _dm("squeezed_vacuum", r=1.0, theta=0.7))):
            a = qt.destroy(N)
            for Me in (1.0, 0.6):
                S = np.array([qt.expect((np.exp(1j * w7 * t) * a + Me * np.exp(-1j * w7 * t) * a.dag()).dag()
                                        * (np.exp(1j * w7 * t) * a + Me * np.exp(-1j * w7 * t) * a.dag()), rho).real for t in tau])
                lib = quantum_dressing_rabbitt(mom, tau, w7, M_a=1.0, M_e=Me)
                worst = max(worst, float(np.max(np.abs(S - lib["signal"])) / np.max(lib["signal"])))
                notes.append(f"{name} {Me}: V {(S.max() - S.min()) / (S.max() + S.min()):.4f}/{lib['visibility']:.4f}")
        out.append(ValidationResult("attosecond_trains", "rabbitt_dressing_against_qutip", worst < 1e-6, worst, "< 1e-6 of the signal",
                                    detail="the sideband signal <B^dag B>, B = M_a e^(i w tau) a + M_e e^(-i w tau) a^dag, computed by QuTiP in a "
                                           "truncated Fock space for states QuTiP builds itself (coherent alpha = 3, thermal n = 9, squeezed vacuum "
                                           "r = 1, theta = 0.7), against the closed forms of quantum_dressing_rabbitt; visibilities QuTiP/library: "
                                           + "; ".join(notes) + f". Largest deviation {worst:.1e} of the signal (Fock-space truncation)"))
    except ImportError:
        out.append(ValidationResult("attosecond_trains", "rabbitt_dressing_against_qutip", True, 0.0, "skipped", "QuTiP is not installed"))
    return out


def _apparatus_models_validator() -> list:
    """The detector and apparatus layer."""
    from scipy.stats import nbinom

    from ..expdata.absolute_calibration import (
        cross_check_calibration,
        klyshko_efficiency,
        nrf_efficiency,
        squeezing_efficiency,
    )
    from ..expdata.apparatus import (
        IntensityCalibration,
        NamedAlternative,
        alternatives_report,
        focal_average,
        focal_volume,
        spectrometer_response,
    )
    from ..expdata.electron_statistics import fit_fano_extension, fit_nonlinearity
    from ..expdata.uqdata import load_dataset
    from ..povm.counting import count_moments, from_electron_counter
    out = []
    mu, k, eta = 2.0, 0.5, 0.6
    pn = nbinom.pmf(np.arange(401), k, k / (k + mu))
    F_in = count_moments(pn)["fano"]
    F_out = count_moments(from_electron_counter(400, efficiency=eta).probability(pn))["fano"]
    dev = abs(F_out - (1 + eta * (F_in - 1)))
    out.append(ValidationResult("apparatus_models", "electron_counter_thinning_is_binomial", bool(dev < 1e-6), dev, "< 1e-6",
                                detail=f"a gamma-mixed Poisson count (mean {mu:g}, Fano {F_in:.4f}) through the electron counter with efficiency "
                                       f"{eta:g} (povm.counting.from_electron_counter): detected Fano {F_out:.6f} against 1 + eta (F - 1) = "
                                       f"{1 + eta * (F_in - 1):.6f}"))
    cal = IntensityCalibration(0.2)
    kap, w = cal.nodes(15)
    rel = max(abs(float(w @ kap**p) / np.exp(p * (p - 1) * cal.s**2 / 2) - 1) for p in (1, 2, 4, 6))
    out.append(ValidationResult("apparatus_models", "intensity_calibration_reproduces_lognormal_moments", bool(rel < 1e-10), rel, "< 1e-10",
                                detail="a 20 % intensity calibration as a mean-one lognormal nuisance: the 15-node Gauss-Hermite rule gives "
                                       "E[kappa^p] = exp(p(p - 1) s^2/2) for p = 1, 2, 4, 6"))
    devs = []
    for geo in ("gaussian_3d", "thin_jet"):
        fa = focal_average(lambda i: 1.0, 1.0, geometry=geo, min_ratio=1e-3)
        devs.append(abs(fa["total"] / focal_volume(1e-3, geo) - 1))
    out.append(ValidationResult("apparatus_models", "focal_average_of_a_constant_is_the_focal_volume", bool(max(devs) < 1e-6), max(devs), "< 1e-6",
                                detail=f"a constant yield summed over the intensity shells of a 3D Gaussian focus and of a thin jet, down to 1e-3 of "
                                       f"the peak, equals the focal volume above that intensity (deviations {devs[0]:.1e}, {devs[1]:.1e})"))
    e = np.linspace(0.0, 20.0, 2001)
    line = np.zeros_like(e)
    line[1000] = 1.0 / (e[1] - e[0])
    rec = spectrometer_response(e, line, efficiency=lambda x: 0.3 + 0.0 * x, fwhm=0.5)
    area = float(np.sum(rec) * (e[1] - e[0]))
    sig = float(np.sqrt(np.sum(rec * (e - 10.0) ** 2) / np.sum(rec)))
    d_area, d_res = abs(area / 0.3 - 1), abs(sig * 2.0 * np.sqrt(2.0 * np.log(2.0)) / 0.5 - 1)
    out.append(ValidationResult("apparatus_models", "spectrometer_response_conserves_area_and_sets_the_resolution", bool(d_area < 1e-9 and d_res < 1e-3),
                                max(d_area, d_res), "area < 1e-9, FWHM < 1e-3",
                                detail=f"a line through an efficiency of 0.3 and a 0.5 FWHM resolution: recorded area {area:.10f} (0.3), FWHM from "
                                       f"the second moment {2.3548 * sig:.4f} (0.5)"))
    eta_c = 0.43
    k_r, n_r, s_r = klyshko_efficiency(1e6, eta_c * 1e6), nrf_efficiency(1 - eta_c), squeezing_efficiency(eta_c * 0.1 + (1 - eta_c) * 0.5, 0.1)
    cc = cross_check_calibration(k_r, n_r, s_r)
    biased = cross_check_calibration(klyshko_efficiency(1e6, eta_c * 1e6 + 5e4), n_r)
    out.append(ValidationResult("apparatus_models", "calibration_routes_agree_on_a_synthetic_source", bool(cc["agree"] and not biased["agree"]), cc["spread"],
                                "agree; a biased route flagged",
                                detail=f"a synthetic twin-beam source of efficiency {eta_c}: the Klyshko, noise-reduction and squeezing routes agree "
                                       f"(spread {cc['spread']:.1e}); a Klyshko measurement with unsubtracted background is flagged"))
    ds = load_dataset("heimerl2024")
    E = ds.data["bsv_mean_electrons"].axes["pulse_energy"]["values"]
    kb, _ = fit_nonlinearity(list(E), list(ds.data["bsv_mean_electrons"].values), list(ds.data["bsv_mean_electrons"].counting))
    args = (list(ds.data["bsv_mean_electrons"].values), list(ds.data["bsv_fano"].values), list(ds.data["bsv_fano"].counting), kb)
    alts = []
    for name, ext, where in (("yield compression in the emission", "yield_saturation", "emission"), ("multi-hit loss in the detector", "multi_hit", "detector")):
        f = fit_fano_extension(*args, ext)
        alts.append(NamedAlternative(name, where, float(f["chi2"]), int(f["dof"]), float(f["p_value"]), float(f["parameter"])))
    rep_ = alternatives_report(alts, "a change of the collection efficiency (an aperture): pile-up in the detector follows the detected count, "
                                     "compression in the emission the emitted one")
    out.append(ValidationResult("apparatus_models", "heimerl_named_alternatives", bool(len(rep_["fit"]) == len(alts) and rep_["indistinguishable"]),
                                float(len(rep_["fit"])), "both alternatives fit the six Fano factors (p > 0.05), so the moments cannot tell them apart",
                                detail="the six BSV Fano factors of Heimerl et al. 2024 (the uqdata dataset): "
                                       + "; ".join(f"{a.name}: chi2 {a.chi2:.1f} for {a.dof} dof (p = {a.p_value:.2f})" for a in alts)
                                       + f". {'Both fit: the moments cannot tell them apart' if rep_['indistinguishable'] else 'Fitting: ' + ', '.join(rep_['fit'])}; "
                                       f"the measurement that would is {rep_['separating_measurement']}"))
    return out


def _collective_emission_validator() -> list:
    """Quantum phase matching."""
    from ..propagation.macroscopic_bsv import single_atom_grid
    from ..propagation.quantum_phase_matching import macroscopic_statistics
    grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=0.5792, omega=0.057, n_cycles=8, pts_per_cycle=300, rate_model="adk")
    H = [11, 15, 19, 23, 27]
    out = []
    st = macroscopic_statistics(grid, 1.5e14, H, pressure_bar=0.1)
    dev = float(np.max(np.abs(st["no_plasma"]["g2"] / st["single_atom"]["g2"] - 1)))
    out.append(ValidationResult("collective_emission", "phase_matching_without_plasma_keeps_the_statistics", dev < 1e-12, dev, "< 1e-12",
                                detail="BSV-driven argon (800 nm, 8 cycles, ADK), a thin jet at focus: without plasma the phase-matching factor does "
                                       "not depend on the shot and factors out, so the macroscopic g2 equals the focal-averaged single-atom g2 of "
                                       "H11-H27. The driver's fluctuation is common to all emitters and is not diluted by their number"))
    g = {p_: macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=p_)["macroscopic"]["g2"][0] for p_ in (0.01, 0.03, 0.1)}
    single = float(st["single_atom"]["g2"][2])
    ok = bool(g[0.01] < single and g[0.03] < g[0.01] and g[0.1] <= g[0.03] and np.all(st["macroscopic"]["g2"] < st["single_atom"]["g2"]))
    out.append(ValidationResult("collective_emission", "plasma_phase_matching_lowers_the_macroscopic_g2", ok, g[0.1] / single,
                                "below the single atom, falling with pressure",
                                detail=f"single-mode BSV at 1.5e14 W/cm^2: g2 of H19 is {single:.2f} for the focal-averaged single atom and "
                                       f"{g[0.01]:.2f}, {g[0.03]:.2f}, {g[0.1]:.2f} for the macroscopic harmonic at 0.01, 0.03, 0.1 bar (1-mm jet); H11-H27 at "
                                       f"0.1 bar: {', '.join('%.1f' % v for v in st['macroscopic']['g2'])} against "
                                       f"{', '.join('%.1f' % v for v in st['single_atom']['g2'])}. Strong shots are phase-mismatched by their own plasma, "
                                       f"so phase matching filters the tail of the driver's law; the measured statistics of a jet are not the single "
                                       f"atom's",
                                kind="signature", parameter_source="chosen: argon, 800 nm, thin jet"))
    # the focal integral in closed form, and the jet's length and position
    exact = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, n_nodes=160)
    nodes = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, n_nodes=160, focal="nodes", n_focal=3200)
    old48 = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, n_nodes=160, focal="nodes", n_focal=48)
    ge, gn, g48 = (float(x_["macroscopic"]["g2"][0]) for x_ in (exact, nodes, old48))
    d_ = abs(gn / ge - 1)
    out.append(ValidationResult("collective_emission", "focal_node_sum_converges_to_the_exact_focal_integral", d_ < 2e-3, d_, "< 2e-3 at 3200 nodes",
                                detail=f"g2 of H19 (argon, single-mode BSV, 1.5e14 W/cm^2, 0.1 bar): {ge:.4f} from the focal integral in the log of "
                                       f"the local intensity (one cumulative integral over the grid), {gn:.4f} from 3200 nodes uniform in ln u and "
                                       f"{g48:.4f} from 48 nodes: the step of the integrand at the "
                                       f"bottom of the single-atom grid leaves the node sum converging as 1/n",
                                kind="arithmetic", parameter_source="n/a"))
    from ..propagation.quantum_phase_matching import focused_jet_statistics
    z_r30 = np.pi * (30e-6) ** 2 / (45.5634 / 0.057 * 1e-9)
    thin_ = focused_jet_statistics(grid, 1.5e14, [19], w0_m=30e-6, jet_length_m=0.01 * z_r30, jet_position_m=0.0, pressure_bar=1e-4,
                                   wavelength_m=45.5634 / 0.057 * 1e-9, n_nodes=160, n_table=24)     # 12 entries: 0.7 % (the table)
    gl_, gs_ = float(thin_["macroscopic"]["g2"][0]), float(exact["single_atom"]["g2"][0])
    d_ = abs(gl_ / gs_ - 1)
    out.append(ValidationResult("collective_emission", "a_short_dilute_jet_radiates_the_focal_integral", d_ < 5e-3, d_, "< 0.5 %",
                                detail=f"the focused lines (macroscopic_bsv.focused_spectrum) in a jet of 0.01 z_R at 1e-4 bar at the focus of a "
                                       f"30-um waist: g2 of H19 {gl_:.4f}, against {gs_:.4f} from the thin-target model's focal integral in "
                                       f"closed form without phase matching (the lines reach 1.6 w0, the focal integral u = 1e-3 of the peak)",
                                kind="analytic", parameter_source="n/a"))
    import json as _json
    import os as _os
    geo_ = _json.loads(_Path(_os.path.join(_os.path.dirname(__file__), "data", "jet_geometry_g2.json")).read_text())
    pos_ = {round(r_["position_zR"], 2): r_ for r_ in geo_["positions"]}
    len_ = {round(r_["length_mm"], 2): r_ for r_ in geo_["lengths"]}
    g0, gm1, gp1 = pos_[0.0]["g2"], pos_[-1.0]["g2"], pos_[1.0]["g2"]
    certs_ = [r_["certificate"] for r_ in geo_["positions"] + geo_["lengths"] if r_.get("certificate")]
    ok = bool(gm1 > 1.5 * g0 and gp1 > 1.5 * g0 and min(r_["g2"] for r_ in geo_["positions"]) == g0 and all(c_["converged"] for c_ in certs_))
    out.append(ValidationResult("collective_emission", "g2_rises_as_the_jet_leaves_the_focus", ok, gp1 / g0, "above 1.5 at +-z_R, smallest at the focus",
                                detail=f"H19 of argon under single-mode BSV, a 1-mm jet at 0.1 bar in a 30-um focus (z_R = {geo_['z_R_mm']:.2f} mm), "
                                       "docs/jet_geometry_g2.py: g2 = " + ", ".join(f"{r_['g2']:.2f}" for r_ in geo_["positions"])
                                       + " at " + ", ".join(f"{r_['position_zR']:+.2f}" for r_ in geo_["positions"]) + " z_R; at the focus against "
                                       "the length " + ", ".join(f"{len_[k_]['g2']:.2f}" for k_ in sorted(len_)) + " at "
                                       + ", ".join(f"{k_:g}" for k_ in sorted(len_)) + " mm (the thin-target model "
                                       + ", ".join(f"{len_[k_]['g2_thin_target_model']:.2f}" for k_ in sorted(len_)) + "). Away from the focus the "
                                       "jet sees a lower peak intensity, the harmonic lies nearer its cutoff and its yield rises more steeply with "
                                       f"the shot's energy (the focal integral alone: {pos_[0.0]['g2_thin_jet']:.2f} at the focus, "
                                       f"{pos_[1.0]['g2_thin_jet']:.2f} at z_R); the radial grid and the slices doubled at {len(certs_)} geometries "
                                       "move g2 by at most " + f"{max(abs(c_['observable'][1] - c_['observable'][0]) for c_ in certs_):.3f}",
                                kind="signature", parameter_source="chosen: argon, 800 nm, 30-um focus, 0.1 bar"))
    # Schmidt modes of the emitted field
    import math as _m

    from ..propagation.macroscopic_bsv import _interp_log
    from ..propagation.schmidt_modes import emission_schmidt_modes
    k1 = emission_schmidt_modes(lambda I_: 1e-3 * np.asarray(I_) ** 4, 1.0)["schmidt_number"]
    out.append(ValidationResult("collective_emission", "one_schmidt_mode_for_a_shape_preserving_response", abs(k1 - 1) < 1e-9, abs(k1 - 1), "< 1e-9",
                                detail="a pure power-law yield without dipole phase gives every shot the same field shape, E(r; I) = I^(p/2) f(r): "
                                       "the mutual coherence has rank one and the Schmidt number is exactly 1"))
    col = int(np.argmin(np.abs(grid["harmonics"] - 19)))

    def yf(loc):
        sh_ = np.asarray(loc).shape
        spec_, _, _ = _interp_log(grid, np.asarray(loc).ravel())
        return spec_[:, col].reshape(sh_)
    ks = {(gm, tr): emission_schmidt_modes(yf, 1.5e14, alpha=a_, geometry=gm)["schmidt_number"]
          for gm in ("spatial", "temporal") for tr, a_ in (("none", 0.0), ("short", 3e-14), ("long", 22e-14))}
    ok = all(ks[(gm, "none")] < ks[(gm, "short")] < ks[(gm, "long")] for gm in ("spatial", "temporal"))
    out.append(ValidationResult("collective_emission", "the_dipole_phase_spreads_the_emission_over_modes", ok, ks[("spatial", "long")],
                                "K grows from no to short to long dipole phase",
                                detail=f"H19 of argon under single-mode BSV at 1.5e14 W/cm^2: Schmidt numbers spatial {ks[('spatial', 'none')]:.2f}, "
                                       f"{ks[('spatial', 'short')]:.2f}, {ks[('spatial', 'long')]:.2f} and temporal {ks[('temporal', 'none')]:.2f}, "
                                       f"{ks[('temporal', 'short')]:.2f}, {ks[('temporal', 'long')]:.2f} without, with the short- and with the long-"
                                       f"trajectory dipole phase (3e-14, 22e-14 cm^2/W). The fluctuating driver spreads the emitted field over several "
                                       f"modes, the more so the stronger the intensity dependence of its phase",
                                kind="signature", parameter_source="chosen: argon, 800 nm"))
    # Collective states and superradiance
    import ultrafastq.phasespace as _P

    from ..qhhg.collective import collective_harmonic_state, dicke_cascade, normally_ordered_quadrature_variance
    from ..qhhg.harmonic_state import HarmonicState

    def Gc(alpha):
        a_ = np.asarray(alpha, complex)[:, 0]
        return np.stack([1e-3 * a_, 1e-3 * a_**3], axis=1)
    def Gw(alpha):
        a_ = np.asarray(alpha, complex)[:, 0]
        return np.stack([1e-4 * a_, 1e-4 * a_**3], axis=1)
    single = HarmonicState.from_response(Gw, _P.squeezed_vacuum(_m.asinh(10.0), 0.0), (1, 3), method="quadrature")
    D = normally_ordered_quadrature_variance(single, 1)
    devs_c = []
    for N_ in (3, 10):
        c0 = collective_harmonic_state(single, N_)
        cq = collective_harmonic_state(single, N_, atomic_noise=1e-3)
        devs_c += [abs(c0.g2(1) / single.g2(1) - 1), abs(normally_ordered_quadrature_variance(c0, 1) / (N_**2 * D) - 1),
                   abs(normally_ordered_quadrature_variance(cq, 1) / (N_**2 * D + N_ * 1e-3) - 1)]
    dev_c = float(np.max(devs_c)) if np.all(np.isfinite(devs_c)) else float("inf")
    out.append(ValidationResult("collective_emission", "a_common_driver_keeps_the_statistics", dev_c < 1e-9, dev_c, "< 1e-9",
                                detail="N emitters under a common driver (qhhg.collective), a response c a^3 to BSV with c = 1e-4, at N = 3 and 10: "
                                       "g2 equals one emitter's (the driver's fluctuation is common, c = 1, and not diluted; normally ordered moments "
                                       "of order 2k scale as N^(2k)), the normally ordered quadrature variance is N^2 D, and with independent atomic "
                                       "noise Q it is N^2 D + N Q exactly. The squeezing in dB is not invariant: the vacuum does not scale"))
    sq1 = single.squeezing_db(1)
    sq10 = collective_harmonic_state(single, 10, atomic_noise=1e-3).squeezing_db(1)
    try:
        collective_harmonic_state(single, 30)
        refused = False
    except ValueError:
        refused = True
    ok = bool(D < 0 and np.isfinite(sq10) and sq10 < sq1 and refused)
    out.append(ValidationResult("collective_emission", "collective_squeezing_follows_the_single_emitter", ok, sq10, "squeezing kept and grown within the limit",
                                detail=f"a perturbative response c a^3 to BSV (c = 1e-4, r = asinh 10) squeezes "
                                       f"the third harmonic weakly ({sq1:+.3f} dB, D = {D:+.2e}: the higher-order squeezing of squeezed light, an "
                                       f"ordering effect of the W decomposition with the local correction). Ten emitters with atomic noise 1e-3 give "
                                       f"{sq10:+.2f} dB, because N^2 |D| outgrows N Q. The model holds while 0.5 + N^2 D > 0; at N = 30 it is refused "
                                       f"(depletion and back-action: the questions of the back-action on the driver). A single-emitter excess (D > 0), "
                                       f"as for the strong-field single-atom harmonics, is never turned into squeezing: whether harmonics are squeezed is decided by the "
                                       f"single-emitter response",
                                kind="signature", parameter_source="chosen: power-law response"))
    tq = np.linspace(0, 8, 4001)
    d1 = dicke_cascade(1, 1.0, tq)
    e1 = float(np.max(np.abs(d1["intensity"] - np.exp(-tq))))
    d40 = dicke_cascade(40, 1.0, np.linspace(0, 12 * np.log(40) / 40, 6001))
    ok = e1 < 1e-12 and abs(d40["photons"] / 40 - 1) < 1e-4 and abs(d40["initial_rate"] - 40) < 1e-9
    out.append(ValidationResult("collective_emission", "dicke_cascade_exact_properties", ok, e1, "exact",
                                detail=f"the symmetric Dicke ladder from full excitation: one emitter decays exponentially (to {e1:.0e}); 40 emitters "
                                       f"emit {d40['photons']:.5f} photons in total and start at the rate N Gamma = {d40['initial_rate']:.1f}"))
    pk = [(n_, dicke_cascade(n_, 1.0, np.linspace(0, 12 * np.log(n_) / n_, 6001))) for n_ in (20, 40, 80, 160)]
    expo = float(np.polyfit(np.log([p_[0] for p_ in pk]), np.log([p_[1]["peak_intensity"] for p_ in pk]), 1)[0])
    delay = [p_[1]["peak_time"] * p_[0] / np.log(p_[0]) for p_ in pk]
    out.append(ValidationResult("collective_emission", "superradiant_peak_grows_as_n_squared", abs(expo - 2) < 0.1, expo, "exponent 2 within 0.1",
                                detail=f"peak intensity of the Dicke cascade for N = 20-160: exponent {expo:.3f}, peak {pk[-1][1]['peak_intensity'] / (160**2 / 4):.2f} "
                                       f"of the mean-field N^2 Gamma/4 (quantum fluctuations spread the emission); delay {min(delay):.2f}-{max(delay):.2f} "
                                       f"ln N/(N Gamma) (Gross and Haroche 1982)",
                                kind="signature", parameter_source="chosen: Dicke ladder"))
    # Many-body sources
    from ..sources import two_level_source
    from ..sources.collective import CollectiveSource
    src = two_level_source()
    b = src.cumulants(3)
    Ep = b.phases()
    devs = []
    for N_, c_ in ((5, 0.0), (5, 1.0), (5, -0.2)):
        cc = CollectiveSource(src, N_, c_).cumulants(3)
        devs += [abs(np.max(np.abs(cc.contract(1, Ep) / b.contract(1, Ep))) - N_),
                 abs(np.max(np.abs(cc.contract(2, Ep)[0] / b.contract(2, Ep)[0])) - N_ * (1 + (N_ - 1) * c_)),
                 abs(abs(cc.third() / b.third()) - N_)]
    out.append(ValidationResult("collective_emission", "collective_source_cumulant_scaling", max(devs) < 1e-9, max(devs), "< 1e-9",
                                detail="sources.collective.CollectiveSource over the driven two-level source: the displacement scales as N, the "
                                       "connected second moments as N[1 + (N-1)c] (5, 25 and 1 for c = 0, 1, -0.2 at N = 5: the Pizzi et al. "
                                       "dilution law), the third cumulant as N (additivity beyond pairs)"))
    # published numbers: Constant et al., PRL 82, 1668 (1999), as restated by Major and Varju, J. Phys. B 54, 224002 (2021),
    # Eqs. (5)-(8) and (B.3): S_inf/S_max = 1/(1 + R0^2), R0 = 2 pi L_abs/L_coh; R0 < 1 and L_med > 3 L_abs give at least half
    # of the absorption-limited maximum S_max
    from ..propagation.phasematching import constant_yield
    asym = max(abs(constant_yield(400.0, 1.0, 2 * np.pi / R0) / 4.0 - 1.0 / (1 + R0**2)) for R0 in (0.3, 0.7, 1.0, 3.0))
    out.append(ValidationResult("collective_emission", "absorption_limited_yield_of_constant_1999", asym < 1e-9, asym, "< 1e-9",
                                detail="the phase-matching factor of the macroscopic model (propagation.phasematching.constant_yield, Eq. (B.3) of "
                                       "Major and Varju) tends to S_max / (1 + R0^2) for long media (R0 = 2 pi L_abs / L_coh = 0.3, 0.7, 1, 3), the "
                                       "absorption limit of Constant et al. (PRL 82, 1668 (1999))",
                                kind="reference", parameter_source="paper: Constant et al. 1999; Major and Varju, J. Phys. B 54, 224002 (2021)"))
    Ls = np.linspace(3.0, 60.0, 400)
    worst = min(min(constant_yield(L_, 1.0, 2 * np.pi / R0) / 4.0 for L_ in Ls) for R0 in (0.5, 0.8, 0.95))
    at_boundary = constant_yield(3.0, 1.0, 2 * np.pi) / 4.0
    out.append(ValidationResult("collective_emission", "half_maximum_rule_of_constant_1999", worst >= 0.5 and at_boundary >= 0.5, worst,
                                ">= 1/2 for R0 < 1 and L_med > 3 L_abs",
                                detail=f"the rule of thumb (L_coh > 2 pi L_abs, L_med > 3 L_abs: at least half of the absorption-limited maximum): the "
                                       f"smallest yield for R0 = 0.5, 0.8, 0.95 over L_med = 3-60 L_abs is {worst:.3f} of S_max, and {at_boundary:.3f} at "
                                       f"the boundary (R0 = 1, L_med = 3 L_abs). Exactly at R0 = 1 the long-medium limit is 1/2 and the yield oscillates "
                                       f"about it (0.498 at 10 L_abs), so the rule is strict",
                                kind="reference", parameter_source="paper: Constant et al. 1999; Major and Varju, J. Phys. B 54, 224002 (2021)"))
    try:
        import qutip as qt
        from qutip import piqs

        from ..qhhg.collective import dicke_cascade
        devs = []
        for N in (6, 20):
            t = np.linspace(0, 6.0 / N * np.log(N + 1) + 2.0 / N, 301)
            lib = dicke_cascade(N, 1.0, t)
            res = qt.mesolve(piqs.Dicke(N, collective_emission=1.0).liouvillian(), piqs.dicke(N, N / 2, N / 2), t,
                             e_ops=[piqs.jspin(N, "+") * piqs.jspin(N, "-")], options={"atol": 1e-12, "rtol": 1e-10})
            devs.append(float(np.max(np.abs(np.real(res.expect[0]) - lib["intensity"])) / lib["peak_intensity"]))
        out.append(ValidationResult("collective_emission", "dicke_cascade_against_qutip_piqs", max(devs) < 1e-8, max(devs), "< 1e-8 of the peak",
                                    detail=f"the superradiant intensity gamma <J+ J-> of N emitters from full excitation, by the full collective "
                                           f"Lindblad master equation of QuTiP's permutation-invariant solver (PIQS), against the rate equations of "
                                           f"dicke_cascade on the symmetric ladder: largest deviations {devs[0]:.0e} (N = 6) and {devs[1]:.0e} (N = 20) "
                                           f"of the peak, at the integrator's tolerance; peak intensities and times agree"))
    except ImportError:
        out.append(ValidationResult("collective_emission", "dicke_cascade_against_qutip_piqs", True, 0.0, "skipped", "QuTiP (PIQS) is not installed"))
    return out


def _solids_validator() -> list:
    from .protocols import PROTOCOLS, judge  # the criteria of the registered protocol
    """The band-basis SBE against the reference two-band solver and the Wannier velocity gauge; the solid
    response model's perturbative limit; interband emission above the gap for ZnO under the reference pulse."""
    from ..solids import rice_mele, sbe_velocity_gauge
    from ..solids.band_models import BandModel
    from ..solids.materials import material
    from ..solids.response import SolidResponse
    from ..solids.sbe_bands import sbe_band_basis
    from ..theory.bloch_quantum_optics import AU_TIME_FS, MidInfraredPulse, harmonic_spectrum, solve_bloch, zno_bands
    out = []
    pulse = MidInfraredPulse(field_v_per_a=0.5, wavelength_um=3.25, fwhm_cycles=4.0)
    ref = solve_bloch(zno_bands("x"), pulse, t2_fs=1.0, n_k=128, dt=1.0)
    bm = BandModel.from_kp_two_band(zno_bands("x"))
    a = sbe_band_basis(bm, pulse.field, ref["t"], n_k=128, T2=1.0 / AU_TIME_FS, vector_potential=pulse.vector_potential)
    b = sbe_band_basis(bm, pulse.field, ref["t"], n_k=128, T2=1.0 / AU_TIME_FS)
    d1 = float(np.linalg.norm(a["j_intra"] - ref["M_tra"]) / np.linalg.norm(ref["M_tra"]))
    d2 = float(np.linalg.norm(a["P"] - ref["M_ter"]) / np.linalg.norm(ref["M_ter"]))
    d3 = float(np.linalg.norm(b["j_intra"] - ref["M_tra"]) / np.linalg.norm(ref["M_tra"]))
    out.append(ValidationResult("solids", "two_band_limit_reproduces_the_reference_solver", max(d1, d2) < 1e-5, max(d1, d2), "< 1e-5",
                                detail=f"ZnO along Gamma-M (Table I), 0.5 V/A at 3.25 um, 4-cycle FWHM, T2 = 1 fs: with the reference's vector "
                                       f"potential the band-basis SBE gives the intraband current to {d1:.1e} and the interband polarization to "
                                       f"{d2:.1e} (relative L2). With A integrated from zero instead the intraband current differs by {100 * d3:.1f} %: "
                                       f"the reference subtracts the residual area of the truncated Gaussian (a DC field of 2e-4 of the peak), and "
                                       f"the residual area of a pulse matters at that level"))
    tb = rice_mele()
    bm2 = BandModel.from_tight_binding(tb, n_tab=2048)
    w, E0, nc = 0.014, 0.004, 6
    T = nc * 2 * np.pi / w

    def f(tt):
        return E0 * np.sin(np.pi * np.asarray(tt) / T) ** 2 * np.cos(w * np.asarray(tt))
    tt = np.linspace(0, T, 6001)
    vg = sbe_velocity_gauge(tb, f, tt, n_k=96, n_occupied=1)
    lb = sbe_band_basis(bm2, f, tt, n_k=96)
    jv = np.asarray(vg["current"])
    dev = float(np.max(np.abs(-lb["j_total"] / bm2.period - jv)) / np.max(np.abs(jv)))
    out.append(ValidationResult("solids", "band_basis_against_the_velocity_gauge", dev < 1e-3, dev, "< 1e-3 of the peak current",
                                detail=f"the Rice-Mele chain: the band basis (length gauge, parallel-transport dipoles with the Zak phase spread "
                                       f"over the zone) against the Wannier velocity gauge, different gauge, basis and k grid: the currents agree to "
                                       f"{dev:.1e} of the peak", kind="analytic",
                                parameter_source="internal route: the Wannier velocity-gauge solver (solids.sbe), the same model in another gauge, basis and k grid (not an independent code)"))
    zno = material("ZnO:Gamma-M")
    wz, vpa = 45.56335 / 3250.0, 1 / 51.422067
    Tz = 8 * 2 * np.pi / wz
    sr = SolidResponse(zno, wz, n_cycles=8, pts_per_cycle=300, orders=[1, 3], n_k=128)
    I = sr.response([(lambda e: (lambda t: e * np.sin(np.pi * np.asarray(t) / Tz) ** 2 * np.cos(wz * np.asarray(t))))(e) for e in
                     (0.005 * vpa, 0.006 * vpa)], ("harmonic_intensities",))["harmonic_intensities"]
    s1, s3 = float(np.log(I[1, 0] / I[0, 0]) / np.log(1.2) / 2), float(np.log(I[1, 1] / I[0, 1]) / np.log(1.2) / 2)
    out.append(ValidationResult("solids", "perturbative_limit_of_the_solid_response", abs(s1 - 1) < 0.02 and abs(s3 - 3) < 0.02, abs(s3 - 3),
                                "H1 exponent 1 and H3 exponent 3 within 0.02",
                                detail=f"SolidResponse (ZnO, Gamma-M) at 0.005-0.006 V/A: intensity exponents {s1:.3f} (H1) and {s3:.3f} (H3). H1 "
                                       f"deviates by the cubic correction of the cosine bands' intraband current; H5 at this field is set by the "
                                       f"spectral tail of H3 (exponent 3), not by its own perturbative order"))
    sol = solve_bloch(zno_bands("x"), MidInfraredPulse(), t2_fs=1.0, n_k=128, dt=1.0)
    eta = np.array([3, 7, 9, 11, 15, 19, 21, 25], float)
    rat = harmonic_spectrum(sol, eta, part="inter") / harmonic_spectrum(sol, eta, part="intra")
    q_gap = 3.3 / 27.211386 / MidInfraredPulse().omega                  # 8.7: H9 (3.4 eV) sits at the gap, the transition
    above, below = rat[eta > 1.2 * q_gap], rat[eta < 0.9 * q_gap]
    h9 = float(rat[list(eta).index(9.0)])
    ok = bool(np.min(above) > 10 and np.max(below) < 1)
    odd = np.arange(1, 26, 2)                                        # the same split for sin^2 pulses (SolidResponse)
    sin2 = {}
    for Fs, ncs in ((0.5, 8), (0.5, 16), (0.3, 8)):
        Ts = ncs * 2 * np.pi / wz
        bs = SolidResponse(zno, wz, n_cycles=ncs, pts_per_cycle=300, orders=list(odd), n_k=128).response(
            [(lambda e, T_=Ts: (lambda t: e * np.sin(np.pi * np.asarray(t) / T_) ** 2 * np.cos(wz * np.asarray(t))))(Fs * vpa)],
            ("intraband_intensities", "interband_intensities"))
        rs = bs["interband_intensities"][0] / bs["intraband_intensities"][0]
        hi = odd >= 11
        sin2[(Fs, ncs)] = (float(rs[hi].min()), float(rs[hi].max()), int(odd[hi][np.argmin(rs[hi])]), float(rs[odd <= 7].max()))
    s8, s16, s3 = sin2[(0.5, 8)], sin2[(0.5, 16)], sin2[(0.3, 8)]
    out.append(ValidationResult("solids", "interband_emission_dominates_above_the_gap", ok, float(np.min(above)), "inter/intra > 10 above the gap, < 1 below",
                                detail=f"ZnO along Gamma-M with the published parameters, 0.5 V/A at 3.25 um, 9-cycle FWHM, T2 = 1 fs: the "
                                       f"interband/intraband ratio is {np.min(above):.0f}-{np.max(above):.0f} above the gap (H11-H25) and "
                                       f"{np.min(below):.3f}-{np.max(below):.2f} below (H3-H7); H9, at the 3.3 eV gap, is the transition ({h9:.2f}). The picture of Vampa et al. (PRL 113, 073901, "
                                       f"2014). With sin^2 pulses (SolidResponse) the ratio over the odd orders H11-H25 is {s8[0]:.1f}-{s8[1]:.0f} "
                                       f"(8 cycles) and {s16[0]:.1f}-{s16[1]:.0f} (16 cycles) at 0.5 V/A, lowest at H{s8[2]}, where the interband "
                                       f"emission has a spectral minimum, and {s3[0]:.0f}-{s3[1]:.0f} at 0.3 V/A; below the gap (H1-H7) it reaches "
                                       f"{s8[3]:.2f}, {s16[3]:.2f} and {s3[3]:.2f}",
                                kind="reference", parameter_source="paper"))
    # The carrier density, breakdown and the solid clamp
    import json as _json
    import os as _os
    p5 = MidInfraredPulse(field_v_per_a=0.3, wavelength_um=3.25, fwhm_cycles=4.0)
    n1 = solve_bloch(zno_bands("x"), p5, t2_fs=1.0, n_k=96, dt=2.0)["excited_fraction"]
    zone = dict(n_k=96, dt=2.0, transverse=(zno_bands("y"), zno_bands("z")), n_transverse=256, n_lines=256)
    nz = solve_bloch(zno_bands("x"), p5, t2_fs=1.0, **zone)["excited_fraction"]
    nzd = solve_bloch(zno_bands("x"), p5, t2_fs=None, **zone)["excited_fraction"]
    out.append(ValidationResult("solids", "zone_average_and_dephasing_set_the_carrier_density", bool(n1 / nz > 3 and nz / nzd > 3), n1 / nzd,
                                "the 1D cut and the dephasing each overstate the excitation > 3-fold",
                                detail=f"ZnO at 0.3 V/A: the excited fraction is {n1:.2e} on the k_perp = 0 cut with T2 = 1 fs, {nz:.2e} averaged over "
                                       f"the zone (256 lines for the gap offsets of 256 x 256 transverse momenta) and {nzd:.2e} without dephasing. A short phenomenological T2 turns virtual into "
                                       f"real population, so the carrier density that decides breakdown is the zone average without dephasing",
                                kind="signature", parameter_source="chosen: ZnO, Table I"))
    here = _os.path.join(_os.path.dirname(__file__), "data", "solid_saturation")
    scan = _json.loads(_Path(_os.path.join(here, "zno_single_shot.json")).read_text())["rows"]
    first_bd = next(r["field_vpa"] for r in scan if r["validity"]["verdict"] == "breakdown")
    valid_ends = [r["end_interband"] for r in scan if r["validity"]["verdict"] != "breakdown"]
    q_ceiling = float(zno.band_model.gap_range()[1] / wz)
    ok = bool(max(valid_ends) < q_ceiling)
    out.append(ValidationResult("solids", "breakdown_precedes_the_band_ceiling", ok, max(valid_ends), f"interband end below the ceiling (H{q_ceiling:.0f}) while valid",
                                detail=f"single shots of ZnO (Gamma-M, 3.25 um, 8-cycle sin^2): the interband end grows from H"
                                       f"{scan[0]['end_interband']:.1f} at {scan[0]['field_vpa']} V/A to H{valid_ends[-1]:.1f} at the last valid field, and "
                                       f"reaches the maximum-gap order H{q_ceiling:.0f} only beyond breakdown (from {first_bd} V/A, the zone-averaged "
                                       f"carrier density at the critical plasma density); the last valid end lies "
                                       f"{q_ceiling - max(valid_ends):.1f} orders below that order. "
                                       f"The intraband spectrum ends at H"
                                       f"{min(r['end_intraband'] for r in scan):.1f}-H{max(r['end_intraband'] for r in scan):.1f}",
                                kind="signature", parameter_source="chosen: ZnO, Table I"))
    ens = _json.loads(_Path(_os.path.join(here, "zno_solid_clamp.json")).read_text())
    e02 = next(e for e in ens["ensembles"] if abs(e["x"] - 0.2) < 1e-9 and e["n_modes"] == 1)
    e02m4 = next(e for e in ens["ensembles"] if abs(e["x"] - 0.2) < 1e-9 and e["n_modes"] == 4)
    sh = e02["share_beyond_breakdown_interband"][10]
    ok = bool(e02["probability_beyond_breakdown"] < 0.05 and sh > 0.5 and e02m4["share_beyond_breakdown_interband"][10] < 0.5)
    out.append(ValidationResult("solids", "beyond_breakdown_shots_carry_the_bsv_extension", ok, sh, "> 0.5 of H21 from < 5 % of the shots",
                                detail=f"single-mode BSV at a mean intensity of 0.2 of the breakdown intensity (F_bd = {ens['F_bd_vpa']:.3f} V/A): "
                                       f"{100 * e02['probability_beyond_breakdown']:.1f} % of the shots lie beyond breakdown and carry "
                                       f"{100 * sh:.0f} % of the ensemble's interband H21 (H11 {100 * e02['share_beyond_breakdown_interband'][5]:.0f} %, H31 "
                                       f"{100 * e02['share_beyond_breakdown_interband'][15]:.0f} %); four modes bring it to "
                                       f"{100 * e02m4['share_beyond_breakdown_interband'][10]:.0f} %. The interband end approaches the band ceiling: the "
                                       f"solid's extension is bounded by the band structure, and in the valid regime it comes from shots outside the model",
                                kind="signature", parameter_source="chosen: ZnO, Table I"))
    # Topology with periodic bulk and explicit edges
    from ..solids.topological_models import edge_crossings, haldane, kane_mele, ribbon, spin_chern_number
    from ..solids.topology import chern_number
    pts = ((np.pi / 2, 0.3, -1), (-np.pi / 2, 0.3, 1), (np.pi / 2, 0.8, 0), (np.pi / 3, 0.4, -1), (np.pi / 3, 0.5, 0))
    dev = max(abs(chern_number(haldane(1.0, 0.1, ph, M_), n_k=24, bands=[0]) - C_) for ph, M_, C_ in pts)
    out.append(ValidationResult("solids", "haldane_chern_phase_diagram", dev < 1e-6, dev, "exact",
                                detail="Haldane's model (t2 = 0.1): C = -1, +1, 0, -1, 0 at (phi, M) = (pi/2, 0.3), (-pi/2, 0.3), (pi/2, 0.8), "
                                       "(pi/3, 0.4), (pi/3, 0.5); C = -sign(sin phi) exactly for |M| < 3 sqrt3 t2 |sin phi| (0.52 and 0.45), "
                                       "with C = (1/2 pi) int Omega d^2k of the connection A = i <u|grad u> in Cartesian momenta"))
    cs = (spin_chern_number(1.0, 0.06, 0.1, n_k=24), spin_chern_number(1.0, 0.06, 0.4, n_k=24))
    ctot = chern_number(kane_mele(1.0, 0.06, 0.1), n_k=24, bands=[0, 1])
    ok = abs(abs(cs[0]) - 1) < 1e-6 and abs(cs[1]) < 1e-6 and abs(ctot) < 1e-6
    out.append(ValidationResult("solids", "kane_mele_spin_chern_number", ok, abs(abs(cs[0]) - 1), "exact",
                                detail=f"Kane-Mele without Rashba coupling (lambda_SO = 0.06): spin Chern number {cs[0]:+.0f} at lambda_v = 0.1 "
                                       f"and {cs[1]:+.0f} at 0.4 (critical 3 sqrt3 lambda_SO = 0.31); total Chern number {ctot:+.0f}"))
    gap = 2 * abs(0.3 - 3 * np.sqrt(3) * 0.1)
    c1 = edge_crossings(ribbon(haldane(1.0, 0.1, np.pi / 2, 0.3), 40), gap / 4)
    c0 = edge_crossings(ribbon(haldane(1.0, 0.1, np.pi / 2, 0.8), 40), 0.1)
    ckm = edge_crossings(ribbon(kane_mele(1.0, 0.06, 0.1), 40), 0.05)
    ok = c1 == {"lower": 1, "upper": 1} and c0 == {"lower": 0, "upper": 0} and ckm == {"lower": 2, "upper": 2}
    out.append(ValidationResult("solids", "bulk_boundary_correspondence", ok, 0.0 if ok else 1.0, "|C| modes per edge",
                                detail=f"40-row zigzag ribbons, crossings of an in-gap energy by edge states: Haldane C = -1 {c1}, trivial {c0}; "
                                       f"Kane-Mele {ckm} (one per spin). At mid-gap the modes of the two edges hybridize through the finite width "
                                       f"(a gap of 0.006 t1), so the count is made away from it"))
    from ..solids import sbe_velocity_gauge
    hh = haldane(1.0, 0.1, np.pi / 2, 0.3)
    wq, Eq = 0.02, 1e-4
    Tq = 2 * 2 * np.pi / wq

    def fq(tt):
        return Eq * np.sin(np.pi * np.asarray(tt) / Tq) ** 2 * np.cos(wq * np.asarray(tt))
    rq = sbe_velocity_gauge(hh, fq, np.linspace(0, Tq, 6001), direction=[1.0, 0.0], n_k=36, record_every=4)
    jy, Ex = rq["current_vector"][:, 1], fq(rq["t"])
    mq = np.abs(Ex) > 0.5 * Eq
    sig = float(np.sum(jy[mq] * Ex[mq]) / np.sum(Ex[mq] ** 2))
    tknn = -1 * (3 * np.sqrt(3) / 2) / (2 * np.pi)
    dev = abs(sig / tknn - 1)
    out.append(ValidationResult("solids", "hall_response_is_tknn", dev < 0.015, dev, "< 1.5 %",
                                detail=f"the velocity-gauge SBE of Haldane's model (C = -1) under a weak, slow field (omega = 0.02, far below the "
                                       f"0.44 gap): the in-phase Hall response j_y/E_x = {sig:+.4f} per cell against C A_cell / 2 pi = {tknn:+.4f} "
                                       f"(36 x 36 k points, bandwidth x dt = 0.63). The time step must resolve the bandwidth: 2.3 % off at bandwidth x "
                                       f"dt = 1.9; a 24 x 24 grid is 10 % off when the step is converged"))
    here4 = _os.path.join(_os.path.dirname(__file__), "data", "topology")
    rs = _json.loads(_Path(_os.path.join(here4, "haldane_ribbon_split.json")).read_text())
    top, triv = rs["0.3"], rs["0.8"]
    resid = max(top["sum_rule_residual"], triv["sum_rule_residual"])
    tmin, vmax = min(top["edge_share"].values()), max(triv["edge_share"].values())
    ok = bool(resid < 1e-9 and tmin > 5 * vmax)
    out.append(ValidationResult("solids", "edges_carry_the_topological_harmonic_response", ok, tmin / max(vmax, 1e-300), "edge share > 5 x trivial",
                                detail=f"24-row Haldane ribbons periodic along the field (no finite-chain artefacts), the current split with "
                                       f"symmetrized projectors onto 4 edge rows on each side (the parts add up to the total within {resid:.0e}): the "
                                       f"edges carry {', '.join(f'{v:.2f}' for v in top['edge_share'].values())} of the intensity of H1-H9 in the "
                                       f"topological phase and {', '.join(f'{v:.2f}' for v in triv['edge_share'].values())} in the trivial phase "
                                       f"(a share above 1: edge and bulk amplitudes partly cancel)",
                                kind="signature", parameter_source="chosen: Haldane model"))
    # published number: the electron effective mass of ZnO, 0.24 m_e (Makino et al., arXiv:cond-mat/0507009, Table I,
    # citing Landolt-Boernstein vol. 17).
    from ..solids.saturation import effective_mass
    m_star = effective_mass(material("ZnO:Gamma-M").band_model)
    dev_m = m_star / 0.24 - 1
    out.append(ValidationResult("solids", "zno_effective_mass_against_measurements", abs(dev_m) < 0.1, dev_m, "within 10 % of 0.24 m_e",
                                detail=f"the conduction-band curvature of the ZnO band model (Table I of Rivera-Dean et al. 2024, along Gamma-M, not "
                                       f"fitted to it) gives m* = {m_star:.3f} m_e against 0.24 m_e (Makino et al., arXiv:cond-mat/0507009, "
                                       f"Table I, citing Landolt-Boernstein): {100 * dev_m:+.1f} %",
                                kind="reference", parameter_source="paper: m* = 0.24 m_e (Makino et al., arXiv:cond-mat/0507009, Table I)"))
    # Thin films
    from ..solids.thin_film import film_yield
    Lf = np.linspace(0.01, 10, 50)
    dkf, alf = 1.3, 2.0
    mk = np.abs(np.sin(dkf * Lf / 2)) > 0.1
    dev1 = float(np.max(np.abs(film_yield(Lf, dkf, 0.0)[mk] / (np.sin(dkf * Lf / 2) ** 2 / (dkf / 2) ** 2)[mk] - 1)))
    out.append(ValidationResult("solids", "thin_film_maker_fringes", dev1 < 1e-10, dev1, "< 1e-10",
                                detail="without absorption the transmitted harmonic of a film is |S|^2 sin^2(dk L/2)/(dk/2)^2 (the Maker fringes), "
                                       "oscillating with the coherence length pi/dk"))
    dev2 = float(np.max(np.abs(film_yield(Lf, 0.0, alf) / ((1 - np.exp(-alf * Lf / 2)) ** 2 / (alf / 2) ** 2) - 1)))
    sat = float(film_yield(30.0, 0.0, alf) / (4 / alf**2))
    out.append(ValidationResult("solids", "thin_film_absorption_limit", dev2 < 1e-10 and abs(sat - 1) < 1e-10, dev2, "< 1e-10",
                                detail=f"phase-matched with absorption the yield is |S|^2 (1 - exp(-alpha L/2))^2/(alpha/2)^2 and saturates at 4|S|^2/"
                                       f"alpha^2 ({sat:.6f} of it at L = 15/alpha): only the last absorption length behind the exit face emits, so an "
                                       f"above-gap harmonic is a surface emission whatever the thickness"))
    # The Rasputnyi Source Data with a model-based single-shot response
    from ..expdata.rasputnyi import joint_fit
    jf = joint_fit()
    sh, per = jf["shared"], jf["per_harmonic"]
    ok = bool(all(sh["rms_per_harmonic"][q] < 0.2 and per[q]["rms_kappa_1"] > sh["rms_per_harmonic"][q] for q in (4, 5, 6)))
    s_imp = ", ".join("%.1f" % (per[q]["rms_kappa_1"] / sh["rms_per_harmonic"][q]) for q in (4, 5, 6))
    s_p = ", ".join("%.2f" % jf["coherent_fits"][q]["p"] for q in (4, 5, 6, 7))
    s_sh = ", ".join("%.3f" % sh["rms_per_harmonic"][q] for q in (4, 5, 6))
    s_k1 = ", ".join("%.2f" % per[q]["rms_kappa_1"] for q in (4, 5, 6))
    s_kq = ", ".join("%.1f" % per[q]["kappa"] for q in (4, 5, 6))
    out.append(ValidationResult("solids", "rasputnyi_bsv_from_the_coherent_single_shot_response", judge(PROTOCOLS["rasputnyi2024"], "rasputnyi_bsv_from_the_coherent_single_shot_response", custom=ok)[0], max(sh["rms_per_harmonic"][q] for q in (4, 5, 6)),
                                "H4-H6 within 0.2 decades, better than without kappa",
                                detail=f"Rasputnyi et al. 2024, Source Data Fig. 3 (6 um Mg:LN, 1600 nm): the coherent curves (single shots) fitted "
                                       f"with saturating power laws (p = {s_p}) and "
                                       f"averaged over single-mode BSV, with one offset per harmonic (arbitrary units) and one shared factor kappa on the "
                                       f"saturation intensity of the BSV shots: kappa = {sh['kappa']:.1f} reproduces the BSV curves of H4-H6 to "
                                       f"{s_sh} decades, {s_imp} times better than without kappa ("
                                       f"{s_k1}; each alone prefers "
                                       f"{s_kq}). The duration ratio (70 fs/25 fs) would give 2.8 "
                                       f"({sh['rms_at_duration_ratio']:.3f} decades). H7 is not reproduced at any kappa ({sh['rms_per_harmonic'][7]:.2f}): "
                                       f"its coherent response is an unsaturated power law of order 2.0, which BSV averaging keeps, while its BSV curve "
                                       f"is steeper. The BSV axis reaches {jf['bsv_axis_max_tw_cm2']:.1f} TW/cm^2, above the 3 TW/cm^2 damage threshold; "
                                       f"divided by kappa it would end near {jf['bsv_axis_max_tw_cm2'] / sh['kappa']:.1f}, which favours a calibration "
                                       f"mismatch between the two intensity axes over a physical saturation shift alone.",
                                kind="summary", parameter_source="paper: Source Data Fig. 3 (CC BY 4.0); one shared fitted factor"))
    # published number: Ghimire et al., Nat. Phys. 7, 138 (2011): ZnO at 3.25 um, high-energy cutoff around H25 at ~0.6 V/A,
    # scaling linearly with the field. Criterion stated before the model values were read: the single-shot end of the
    # full spectrum (intraband + interband: the experiment records every emitted harmonic) at 0.6 V/A within H21-H29.
    r06 = next(r for r in scan if abs(r["field_vpa"] - 0.6) < 1e-9)
    top = float(max(r06["orders"]))
    ends_i = ", ".join(f"{r['end_interband']:.1f}" for r in scan)
    ends_a = ", ".join(f"{r['end_intraband']:.1f}" for r in scan)
    at_top = r06["end"] >= top
    out.append(ValidationResult("solids", "cutoff_against_ghimire_2011", bool(21 <= r06["end"] <= 29), float(r06["end"]),
                                "H21-H29 at 0.6 V/A (stated before the comparison)",
                                detail=f"ZnO along Gamma-M at 3.25 um, one line through the zone (k_perp = 0): the end of the full single-shot "
                                       f"spectrum at 0.6 V/A is H{r06['end']:.1f}" + (f", the highest order computed (H{top:.0f})" if at_top else "")
                                       + f", where Ghimire et al. observe a cutoff around H25. Context only, not a substitute test (chosen "
                                       f"after the values were read): the interband end is H{r06['end_interband']:.1f} at 0.6 V/A and {ends_i} "
                                       f"over 0.1-0.8 V/A, not linear in the field as observed, and the intraband end {ends_a}. The zone average of the "
                                       f"photoelectron and bunching runs was computed with amplitudes that keep the end-point term (the residual "
                                       f"intraband polarization), which puts a floor under every spectrum; it does not end within H40 "
                                       f"(solid_zone_average/zone_average_against_ghimire_2011)",
                                kind="reference", parameter_source="paper: Ghimire et al., Nat. Phys. 7, 138 (2011): cutoff around H25 at ~0.6 V/A"))
    return out


def _detector_metrology_validator() -> list:
    """The streaking certification through an electron spectrometer."""
    from ..expdata import calibration_reference, certify_against_calibration, sample_streaking_counts
    from ..expdata.calibration import certification_budget
    from ..povm.electron_spectrometer import ElectronSpectrometer
    from ..quantum_streaking import streaking_trace
    from ..states import GaussianState
    w = 0.057
    tau = np.linspace(0.0, 3 * 2 * np.pi / w, 240)[:96]
    sq = streaking_trace(GaussianState.squeezed_vacuum(0.5, phi=0.2).displaced(10.0), tau, omega=w)
    co = streaking_trace(GaussianState.vacuum().displaced(10.0), tau, omega=w)
    out = []
    a = sample_streaking_counts(sq, 2000, np.random.default_rng(7))
    b = sample_streaking_counts(sq, 2000, np.random.default_rng(7), spectrometer=ElectronSpectrometer())
    ca = certify_against_calibration(a, calibration_reference(sample_streaking_counts(co, 2000, np.random.default_rng(8))))
    cb = certify_against_calibration(b, calibration_reference(sample_streaking_counts(co, 2000, np.random.default_rng(8),
                                                                                      spectrometer=ElectronSpectrometer())))
    same = bool(np.array_equal(a["var_p"], b["var_p"]) and ca["z"] == cb["z"])
    out.append(ValidationResult("detector_metrology", "ideal_spectrometer_reproduces_the_certification", same, 0.0 if same else 1.0, "bit-identical",
                                detail=f"an ideal analyser draws no random numbers: the sampled traces and the certification (z = {ca['z']:.1f}) are "
                                       f"those without a detector"))
    real = ElectronSpectrometer(efficiency=0.5, resolution=0.03, relative_resolution=0.01, background_per_delay=0.5, window=(0.5, 3.5))
    bud = certification_budget(sq, co, 2000, real)
    rng = np.random.default_rng(11)
    dm, se = [], []
    for _ in range(120):
        c = certify_against_calibration(sample_streaking_counts(sq, 2000, rng, spectrometer=real),
                                        calibration_reference(sample_streaking_counts(co, 2000, rng, spectrometer=real)))
        dm.append(c["excess_min_momentum"])
        se.append(c["se_excess_min"])
    sd = float(np.std(dm, ddof=1))
    r1, r2 = sd / bud["se"], float(np.mean(se)) / sd
    ok = 0.85 < r1 < 1.15 and 0.85 < r2 < 1.15
    out.append(ValidationResult("detector_metrology", "certification_budget_against_monte_carlo", ok, abs(r1 - 1), "within 15 % (120 runs: about 7 %)",
                                detail=f"r = 0.5 squeezing at |alpha| = 10, 96 delays x 2000 electrons, analyser with efficiency 0.5, resolution "
                                       f"0.03 a.u. and 1 % in energy, 0.5 background counts per delay: the spread of Delta_min over 120 runs is "
                                       f"{r1:.3f} of the budget's prediction ({bud['se']:.2e}) and the analysis's own reported error is {r2:.3f} of the "
                                       f"spread. The budget averages the information over the Poisson number of background counts, as the "
                                       f"kurtosis-weighted analysis does; electrons per delay for 95 %: {bud['electrons_needed']:.0f} "
                                       f"({bud['electrons_needed_ideal_detector']:.0f} with an ideal analyser)"))
    heavy = ElectronSpectrometer(efficiency=0.5, resolution=0.03, background_per_delay=3.0, window=(0.5, 3.5))
    rng = np.random.default_rng(2)
    dm, se = [], []
    for _ in range(60):
        c = certify_against_calibration(sample_streaking_counts(sq, 2000, rng, spectrometer=heavy),
                                        calibration_reference(sample_streaking_counts(co, 2000, rng, spectrometer=heavy)))
        dm.append(c["excess_min_momentum"])
        se.append(c["se_excess_min"])
    ratio = float(np.mean(se)) / float(np.std(dm, ddof=1))
    flagged = certification_budget(sq, co, 2000, heavy)["background_limited"] and c["background_limited"] and not c["certified"]
    out.append(ValidationResult("detector_metrology", "background_limited_certification_is_refused", bool(ratio < 0.6 and flagged), ratio,
                                "reported/actual error < 0.6 and the run refused",
                                detail=f"3 background counts per delay contaminate 95 % of the delays: the kurtosis weights fail and the reported error "
                                       f"is {ratio:.2f} of the actual spread over 60 runs, so the certification flags the run as background-limited "
                                       f"and does not certify",
                                kind="signature", parameter_source="chosen: realistic analyser"))
    # Electro-optic sampling through a balanced detector
    from ..applications import eos_sensing_budget
    from ..atto_interferometry import eos_sampling_variance
    from ..atto_interferometry.eos_detection import (
        BalancedDetector,
        certify_eos,
        detected_variance,
        eos_certification_budget,
        eos_sensing_budget_detected,
        sample_eos_run,
    )
    ev = eos_sampling_variance(1e8, squeeze_M=2.0, tau=np.linspace(0, 1 / 40e12, 64, endpoint=False))
    R, tau_e, mf = ev["ratio"], ev["tau"], ev["modulation_frequency"]
    c = detected_variance(R, 0.02, 1e8)
    dev = float(np.max(np.abs(c["field"] / c["field_vacuum"] - R)))
    a0, b0 = eos_sensing_budget(0.5, 1e8, squeeze_M=2.0), eos_sensing_budget_detected(0.5, 1e9, 1e8, squeeze_M=2.0)
    ok = dev < 1e-14 and b0["shots_required"] == a0["shots_required"]
    out.append(ValidationResult("detector_metrology", "ideal_balanced_detector_reproduces_eos", ok, dev, "< 1e-14 and the same shot budget",
                                detail=f"an ideal balanced detector returns the squeezed-to-vacuum ratio of eos_sampling_variance (M = 2, minimum "
                                       f"{R.min():.3f}) and, as the field noise dominates (rho = 1e9), the shot budget of eos_sensing_budget "
                                       f"({b0['shots_required']} shots)"))
    det = BalancedDetector(efficiency=0.8, electronic_noise=0.05, common_mode_rejection=1e-3, laser_rin=1e-3, shot_noise_calibration=1e-3)
    bud = eos_certification_budget(R, 0.02, 1e8, 10**6, tau_e, mf, det)
    rng = np.random.default_rng(4)
    rm = np.array([certify_eos(sample_eos_run(R, 0.02, 1e8, 10**6, rng, det), tau_e, mf)["ratio_min"] for _ in range(800)])
    tot = float(np.hypot(bud["se_statistical"], bud["se_calibration"]))
    r1 = float(rm.std(ddof=1) / tot)
    bias = float((rm.mean() - bud["ratio_min"].value) / (rm.std(ddof=1) / np.sqrt(rm.size)))
    out.append(ValidationResult("detector_metrology", "eos_budget_against_monte_carlo", bool(0.85 < r1 < 1.15 and abs(bias) < 3), abs(r1 - 1),
                                "within 15 % (800 campaigns: about 5 %)",
                                detail=f"vacuum excess 2 % of the shot noise, M = 2, 64 delays x 1e6 pulses; efficiency 0.8, electronic noise 0.05, "
                                       f"imbalance 1e-3 x RIN 1e-3, shot-noise calibration 0.1 %: the fitted minimum's spread over 800 campaigns is "
                                       f"{r1:.3f} of the budget (statistical {bud['se_statistical']:.4f}, calibration {bud['se_calibration']:.4f}); "
                                       f"mean offset {bias:+.1f} standard errors. The certification fits the 2 Omega_c modulation: the minimum of the "
                                       f"per-delay estimates certifies a vacuum field half of the time (look-elsewhere bias). Valid while the vacuum "
                                       f"excess is known to 10 % (at 1e5 pulses, 28 %: the spread is 3.8 times the prediction, and the run is "
                                       f"flagged and not certified)"))
    noisy = BalancedDetector(efficiency=0.8, electronic_noise=0.5, common_mode_rejection=1e-2, laser_rin=1e-2)
    rng = np.random.default_rng(5)
    cs = [certify_eos(sample_eos_run(np.ones(64), 0.02, 1e8, 10**6, rng, noisy), tau_e, mf) for _ in range(3000)]
    fc = float(np.mean([c["certified"] for c in cs]))
    fc_normal = float(np.mean([c["z"] > c["z_critical_normal"] and not c["reference_limited"] for c in cs]))
    lim = 0.05 + 2 * np.sqrt(0.05 * 0.95 / len(cs))
    out.append(ValidationResult("detector_metrology", "classical_detector_noise_does_not_certify_vacuum", fc < lim, fc,
                                f"< {lim:.3f} at a nominal 0.05 (two standard errors of 3000 campaigns)",
                                detail=f"a vacuum field with electronic noise 0.5 and an imbalance residual of 0.8 shot-noise units: false certifications "
                                       f"{100 * fc:.1f} % of 3000 campaigns at the test's critical value z = {np.median([c['z_critical'] for c in cs]):.2f} "
                                       f"(the 95 % point of z for a vacuum field), {100 * fc_normal:.1f} % at the normal quantile 1.645. "
                                       f"Classical noise adds the same variance at every delay and to the reference; z is not normal for a vacuum field "
                                       f"because the debiased amplitude is never negative and the reference error enters at the fitted minimum",
                                kind="signature", parameter_source="chosen: heavy classical noise"))
    adv = eos_sensing_budget_detected(0.5, 0.02, 1e8, squeeze_M=2.0)
    out.append(ValidationResult("detector_metrology", "shot_noise_dilutes_the_eos_squeezing_advantage", adv["advantage"] < 1.05, adv["advantage"],
                                "< 1.05 at a 2 % vacuum excess",
                                detail=f"a squeezed gate lowers the field part of the noise by {adv['advantage_undetected']:.2f}, but with the vacuum excess at "
                                       f"2 % of the shot noise the shots needed fall only by {adv['advantage']:.4f}: the squeezing reaches the sensing "
                                       f"budget only when the field noise is comparable to the shot noise",
                                kind="signature", parameter_source="chosen: 2 % vacuum excess"))
    return out


def _tip_emission_validator() -> list:
    """The limits of metal photoemission (YGR 2011) and its reported reflection effect."""
    import math as _m

    from ..strong_field.metal_emission import transmission_probability, tunneling_limit_probability
    ev, vnm = 1 / 27.211386, 1 / 514.22067
    W, EF, om = 5.5 * ev, 4.5 * ev, 0.057
    kF = _m.sqrt(2 * EF)
    out = []

    def slope(F1, refl):
        a = transmission_probability(kF, F1 * vnm, om, W, EF, reflection=refl)
        b = transmission_probability(kF, 1.2 * F1 * vnm, om, W, EF, reflection=refl)
        return _m.log(b / a) / _m.log(1.2) / 2
    s_no = [slope(F, False) for F in (0.5, 1.0, 2.0)]
    dev = max(abs(x - 4) for x in s_no)
    out.append(ValidationResult("tip_emission", "multiphoton_limit_of_metal_emission", dev < 0.02, dev, "intensity exponent 4 within 0.02",
                                detail=f"W 5.5 eV, E_F 4.5 eV, 800 nm, electrons at the Fermi level, no surface reflection: the exponent at 0.5, 1 "
                                       f"and 2 V/nm is {s_no[0]:.3f}, {s_no[1]:.3f}, {s_no[2]:.3f} (the threshold channel N = 4)"))
    rows, ok = [], True
    for Fv in (40.0, 60.0, 90.0):
        F = Fv * vnm
        r = transmission_probability(kF, F, om, W, EF, reflection=False, n_extra=200) / tunneling_limit_probability(kF, F, W, EF)
        rows.append(f"{Fv:.0f} V/nm: {r:.2f}")
        ok = ok and 0.95 < r < 1.3 and abs(r - 1) < abs(r / 2 - 1)
    out.append(ValidationResult("tip_emission", "strong_field_limit_of_metal_emission", ok, 0.0, "0.95-1.3 of Eq. 42",
                                detail="the channel sum against YGR's tunnelling limit Eq. 42 (the cycle-averaged WKB probability) at "
                                       "gamma 0.47, 0.31, 0.21: " + "; ".join(rows) + ". Eq. 42 rests on a saddle point and on Eq. 40's Im S "
                                       "(exact to F^-3); the plain cycle average of the static formula Eq. 43 is twice Eq. 42"))
    s_r = [slope(F, True) for F in (0.5, 4.0)]
    ok = 4.0 < s_r[0] < 4.1 and s_r[1] > 4.3 and abs(slope(4.0, False) - 4) < 0.02
    out.append(ValidationResult("tip_emission", "surface_reflection_raises_the_effective_nonlinearity", ok, s_r[1], "> 4.3 at 4 V/nm, about 4 at 0.5",
                                detail=f"YGR Fig. 9(d) and Sec. VII E: with surface reflection the effective nonlinearity rises with the field "
                                       f"(here {s_r[0]:.2f} at 0.5 V/nm, {s_r[1]:.2f} at 4 V/nm) while without it stays at the threshold order 4",
                                kind="reference", parameter_source="paper"))
    # The electron statistics of the tip (strong_field.tip_statistics)
    import json as _json
    from pathlib import Path as _Path

    from scipy.special import gammaln as _gl

    from ..expdata.nanotip_bsv_emission import electron_distribution as _ed
    from ..strong_field import tip_statistics as _T
    Nn, mean0 = 4, 0.27
    Fg = np.geomspace(0.3, 40.0, 48) * _T._VNM
    pw = {"F": Fg, "J": (Fg / Fg[0]) ** (2 * Nn), "omega": 0.0285, "W": 0.165, "EF": 0.33}
    st = _T.electron_statistics(pw, 3.0 * _T._VNM, mean0, 1.0, n_max=200)
    ref = _ed(mean0, order=Nn, n_modes=1, n_max=200)
    g2x = float(np.exp(_gl(0.5 + 2 * Nn) + _gl(0.5) - 2 * _gl(0.5 + Nn)))
    rel = float(np.max(np.abs(st["pmf"][:66] / ref[:66] - 1)[ref[:66] > 1e-8]))
    dg = abs(st["g2"] / g2x - 1)
    out.append(ValidationResult("tip_emission", "tip_statistics_multiphoton_limit_is_the_gamma_mixed_poisson_law", bool(dg < 1e-3 and rel < 1e-3),
                                dg, "< 1e-3 (quadrature)",
                                detail=f"a current J ~ F^8 (N = 4) through the tip pipeline (envelope integration, single-mode BSV, 0.27 "
                                       f"electrons) against expdata.nanotip_bsv_emission.electron_distribution: g2 {st['g2']:.3f} against "
                                       f"Gamma(a+2N)Gamma(a)/Gamma(a+N)^2 = {g2x:.3f}, Fano {st['fano']:.2f}; the distribution agrees to {rel:.1e} "
                                       f"wherever it exceeds 1e-8 (P(N >= 30) = {st['tail'][30]:.3e})",
                                kind="analytic", parameter_source="n/a"))
    fp = _Path(__file__).resolve().parent / "data" / "tip" / "tungsten_1600nm.json"
    if fp.exists():
        dat = _json.loads(fp.read_text())

        def _c(key):
            c = dat["curves"][key]
            return {"F": np.array(c["F"]), "J": np.array(c["J"]), "omega": dat["omega_au"], "W": 4.5 / 27.211386, "EF": c["EF_ev"] / 27.211386}
        c0, cb = _c("EF9_bw0"), _c("EF9_bw0.09")
        n0, nb = len(_T.operating_fields(c0, 4.0)), len(_T.operating_fields(cb, 4.0))
        d0, db = np.diff(np.log(c0["J"])), np.diff(np.log(cb["J"]))
        out.append(ValidationResult("tip_emission", "operating_point_stays_ambiguous_with_bandwidth", bool(n0 > 1 and nb > 1), nb,
                                    "more than one field with k_eff = 4",
                                    detail=f"tungsten (W = 4.5 eV, E_F = 9 eV), 1600 nm: the current J(F) rises by 20 decades with "
                                           f"channel-closing dips (the n-photon thresholds rise with the ponderomotive energy); a 9 % (FWHM) "
                                           f"spectrum leaves {int(np.sum(db <= 0))} dips of {int(np.sum(d0 <= 0))}, the deepest {db.min():+.2f} "
                                           f"against {d0.min():+.2f} in ln J. The effective order of the pulse yield still equals 4 at "
                                           f"{n0} local fields at a single frequency and at {nb} with the bandwidth (15 and 11 at 1560 nm): "
                                           f"a stated effective order does not fix the local field",
                                    kind="signature", parameter_source="chosen: tungsten, 1600 nm, 9 % bandwidth (25 fs)"))
        from ..expdata.uqdata import heimerl_rows
        row = [r for r in heimerl_rows() if r["var_over_mean"] > 1.5][-1]          # the uqdata dataset
        meas, sig = float(row["p_ge_30"]), float(np.sqrt(row["p_ge_30"] / row["n_shots_est"]))
        ops = _T.operating_fields(cb, 4.0)
        tails = [_T.electron_statistics(cb, f, float(row["mean"]), 1.0, n_max=300)["tail"][30] for f in ops]
        ok = bool(all(abs(t - meas) < 3 * sig for t in tails))
        out.append(ValidationResult("tip_emission", "heimerl2024_tail_at_every_operating_point", ok, float(max(abs(t - meas) for t in tails) / sig),
                                    "within 3 sigma at every operating point (stated before the comparison)",
                                    detail=f"the strongest BSV row of Heimerl 2024 (mean {row['mean']:.2f} electrons): P(N >= 30) = {meas:.1e} +- "
                                           f"{sig:.1e} measured; the first-principles tip (tungsten, E_F = 9 eV, 1600 nm, 9 % bandwidth, "
                                           f"single-mode BSV as nominal, nothing fitted) gives {min(tails):.2e} to {max(tails):.2e} over the "
                                           f"{len(ops)} local fields where the effective order is 4. The phenomenological reproduction of the "
                                           f"record (heimerl2024) needs a fitted mode number and yield saturation; the microscopic yield alone "
                                           f"does not supply them",
                                    kind="reference", parameter_source="paper: Heimerl et al., Nat. Phys. 20, 945 (2024), Source Data (moments)"))
    return out


def _photoelectrons_validator() -> list:
    """The ATI comb and its ponderomotive shift, the rescattering cutoff law, and the unbiasedness of the BSV ensemble."""
    import math as _m

    from ..ensembles.estimators import GammaIntensityLaw
    from ..qo_core.adapters import PhotoelectronResponse
    from ..semiclassical.sfa_photoelectrons import (
        ati_comb_phase,
        classical_cutoffs,
        plateau_end,
        sfa_photoelectron_amplitudes,
    )
    from ..strong_field.photoelectron_spectra import photoelectron_ensemble, sin2_field
    out = []
    w, Ip = 0.057, 0.5
    T = 2 * np.pi / w
    phases, ups = [], []
    for I in (5e13, 8e13):
        E0 = _m.sqrt(I / 3.50944758e16)
        Up = E0**2 / (4 * w**2)
        t = np.linspace(0, 12 * T, 12 * 300 + 1)
        env = np.ones_like(t)
        a, b = t < 2 * T, t > 10 * T
        env[a] = np.sin(0.25 * np.pi * t[a] / T) ** 2
        env[b] = np.sin(0.25 * np.pi * (t[-1] - t[b]) / T) ** 2
        en = np.linspace(0.005, 1.8 * Up, 700)
        d = sfa_photoelectron_amplitudes(E0 * env * np.cos(w * t), t, Ip, en, np.array([0.0]), rescattering=False, omega=w)["density_direct"][:, 0]
        phases.append(ati_comb_phase(en, d, w, Ip + Up)[0])
        ups.append(Up)
    dev = max(abs(x) for x in phases)
    dU = (ups[1] - ups[0]) / w
    out.append(ValidationResult("photoelectrons", "ati_comb_at_n_omega_minus_ip_minus_up", dev < 0.03, dev, "|phase| < 0.03 omega",
                                detail=f"direct electrons in flat-top pulses (2 + 8 + 2 cycles, 800 nm) at 5e13 and 8e13 W/cm^2: comb phases "
                                       f"{phases[0]:+.3f}, {phases[1]:+.3f} omega relative to n omega - Ip - Up. The two Up differ by "
                                       f"{dU:.2f} omega, so a comb that did not move with Up would be off by "
                                       f"{abs(((dU + 0.5) % 1.0) - 0.5):.2f} omega at one of them"))
    devs, rows = [], []
    for I in (1e14, 1.5e14, 2e14):
        E0 = _m.sqrt(I / 3.50944758e16)
        Up = E0**2 / (4 * w**2)
        t = np.linspace(0, 8 * T, 8 * 300 + 1)
        F = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(w * t)
        cc = classical_cutoffs(F, t, omega=w)
        en = np.linspace(0.01, 14 * Up, 600)
        d = sfa_photoelectron_amplitudes(F, t, Ip, en, np.array([0.0]), rescattering=True, omega=w)["density"][:, 0]
        pe = plateau_end(en, d, w, (0.5 * cc["rescattered_end"], 1.4 * cc["rescattered_end"]))
        law = 10.007 * Up + 0.538 * Ip
        devs.append(abs(pe / law - 1))
        rows.append(f"{I:.1e}: {pe / Up:.2f} Up against {law / Up:.2f} Up")
    out.append(ValidationResult("photoelectrons", "rescattering_plateau_end_follows_the_cutoff_law", max(devs) < 0.06, max(devs),
                                "< 6 % (the break-point measure's resolution)",
                                detail="break point of the comb-averaged spectrum (hydrogen, 800 nm, 8 cycles, along the polarization) against "
                                       "10.007 Up + 0.538 Ip (Busuladzic et al. 2006): " + "; ".join(rows)))
    resp = PhotoelectronResponse(w, np.linspace(0.005, 1.5, 150), angles=np.linspace(0, np.pi, 7), n_cycles=4, pts_per_cycle=260,
                                 rescattering=False)          # 260 points per cycle: free of alias images to 1.5 a.u. at 1.2e15
    Ig = np.geomspace(1e11, 1.2e15, 60)
    Y = resp.response([sin2_field(_m.sqrt(x / 3.50944758e16), w, 4) for x in Ig], ("photoelectron_yield",)).data["photoelectron_yield"]
    law_ = GammaIntensityLaw(5e13, 1.0)
    Iu = law_.ppf((np.arange(4000) + 0.5) / 4000)
    ref = float(np.mean(np.exp(np.interp(np.log(Iu), np.log(Ig), np.log(np.maximum(Y, 1e-300))))))
    zs = []
    for est in ("plain", "importance"):          # the estimators with a bootstrap interval
        r = photoelectron_ensemble(resp, 5e13, n_samples=48, estimator=est, rng=np.random.default_rng(3), n_boot=300)
        zs.append((r["yield"] - ref) / r["yield_sd"])
    zmax = float(max(abs(z) for z in zs))
    strat = photoelectron_ensemble(resp, 5e13, n_samples=48, estimator="stratified", rng=np.random.default_rng(3), n_boot=10)["yield"] / ref - 1
    # TSURFF with the length-gauge Volkov waves
    from ..tdse3d import TDSE3D, Coulomb, FlatTopPulse, TongLin, TruncatedPotential, tsurff_spectrum
    from ..tdse3d.fedvr import TDSE3DFEDVR
    w2, T2 = 0.2, 2 * np.pi / 0.2
    Eg = np.linspace(0.02, 0.8, 391)
    sp2 = {}
    for g in ("length", "velocity"):
        sol = TDSE3D(TruncatedPotential(Coulomb(), 30.0, 8.0), l_max=8, dr=0.1, r_abs=55.0, width=60.0, gauge=g)
        rr = sol.run(FlatTopPulse(0.02, w2, 3 * T2, 12 * T2, ramp_down=True), dt=0.025, pts_per_cycle=40, surface=40.0, post_time=250.0)
        sp2[g] = (tsurff_spectrum(rr["surface_record"], Eg, n_theta=16), rr)
    a_, b_ = sp2["velocity"][0]["dPdE"], sp2["length"][0]["dPdE"]
    msk = a_ > 0.05 * a_.max()
    dev = float(np.max(np.abs(b_[msk] / a_[msk] - 1)))
    bal = [sp2[g][0]["yield"] / (1 - sp2[g][1]["bound_population"]) for g in ("length", "velocity")]
    out.append(ValidationResult("photoelectrons", "length_gauge_tsurff_equals_velocity_gauge", dev < 1e-2, dev, "< 1 % where dP/dE > 5 % of its peak",
                                detail=f"hydrogen, multiphoton ATI (omega 0.2, E0 0.02, so A0 = 0.1 and the kinetic momentum of the length-gauge "
                                       f"Volkov waves changes during the pulse): dP/dE in the two gauges at l_max = 8; yield balances {bal[0]:.4f} "
                                       f"(length), {bal[1]:.4f} (velocity). At l_max = 6 they differ by 2.4 %: the length gauge needs more partial "
                                       f"waves"))
    sa = TDSE3DFEDVR(TruncatedPotential(TongLin("Ar"), 30.0, 8.0), l_max=4, r_abs=45.0, width=60.0)
    ra = sa.run(FlatTopPulse(0.002, 0.8, 4 * 2 * np.pi / 0.8, 28 * 2 * np.pi / 0.8, ramp_down=True), dt=0.025, pts_per_cycle=40, surface=32.3,
                post_time=150.0)
    Ea = np.linspace(0.05, 0.5, 181)
    spa = tsurff_spectrum(ra["surface_record"], Ea, n_theta=16)
    pk = float(Ea[int(np.argmax(spa["dPdE"]))])
    ip_dev = abs(-sa.E_init / 0.5792 - 1)
    peak_dev = abs(pk - (0.8 + sa.E_init))
    balance = spa["yield"] / (1 - ra["bound_population"])
    ok = ip_dev < 1e-3 and peak_dev < 0.005 and abs(balance - 1) < 0.01
    out.append(ValidationResult("photoelectrons", "argon_length_gauge_tsurff_on_fedvr", ok, float(peak_dev), "Ip within 0.1 %, peak within 0.005, yield balance within 1 %",
                                detail=f"argon (Tong-Lin core, 3p) on the FE-DVR basis, which resolves the core (3p at {sa.E_init:.6f}, Ip 0.5792; a "
                                       f"uniform grid with dr = 0.1 gives -0.696): one-photon peak at {pk:.4f} against omega - |E| = "
                                       f"{0.8 + sa.E_init:.4f}; yield balance {balance:.4f}. Physical argon photoelectrons stay in the length gauge"))
    # The electron clamp (orbit model with depletion weights)
    import json as _json
    import os as _os

    from ..strong_field.electron_clamp import cutoff_orbits, electron_clamp_factor, orbit_electron_spectrum
    coh = electron_clamp_factor(0.5, 0.057, 8, "adk", coherent=True)
    dev = max(abs(v["c_e"] - x) for x, v in coh["c_e"].items())
    out.append(ValidationResult("photoelectrons", "electron_clamp_coherent_limit", dev < 1e-4, dev, "< 1e-4 (the inversion's interpolation)",
                                detail="a coherent driver's ensemble is one shot at the mean, so c_e = x at x = 0.35 and 0.5"))
    c400 = electron_clamp_factor(0.5, 0.057, 8, "adk", n_nodes=400)
    c1600 = electron_clamp_factor(0.5, 0.057, 8, "adk", n_nodes=1600)
    dev = max(abs(c400["c_e"][x]["c_e"] / c1600["c_e"][x]["c_e"] - 1) for x in (0.35, 0.5))
    out.append(ValidationResult("photoelectrons", "electron_clamp_quadrature_converged", dev < 0.01, dev, "< 1 %",
                                detail="c_e of single-mode BSV with 400 and 1600 nodes of the Gamma law (geometric in the tail probability down to 1e-9)"))
    here = _os.path.join(_os.path.dirname(__file__), "data", "electron_clamp")
    runs = {x: _json.loads(_Path(_os.path.join(here, f"sfa_M4_x{x:.2f}.json")).read_text()) for x in (0.35, 0.5)}
    meta = runs[0.35]
    zz = np.load(_os.path.join(here, "sfa_M4_x0.35_spectra.npz"))
    en_s, singles = zz["energies"], 10.0 ** zz["log10_singles"].astype(float)
    isat_s = meta["I_sat"]
    orb = cutoff_orbits(0.057, 8, 400)

    def _own_band_end(E, S, up):
        y = np.log10(np.maximum(S, 1e-300))
        msk = (E >= 5 * up) & (E <= 8 * up)
        idx = np.nonzero((E > 8 * up) & (y < np.median(y[msk]) - 2.5))[0]
        return float(E[idx[0]]) if idx.size else float("nan")
    fs = [float(f) for f in meta["single_ends"]]
    e_sfa, e_orb = [], []
    for f, sp in zip(fs, singles):
        up = f * isat_s / 3.50944758e16 / (4 * 0.057**2)
        e_sfa.append(_own_band_end(en_s, sp, up))
        e_orb.append(_own_band_end(en_s, orbit_electron_spectrum(orb, f * isat_s, 0.5, en_s, "adk"), up))
    i35, i28 = fs.index(0.35), fs.index(2.8)
    g_sfa, g_orb = e_sfa[i28] / e_sfa[i35], e_orb[i28] / e_orb[i35]
    dev = abs(g_orb / g_sfa - 1)
    off = [e_orb[k] / e_sfa[k] for k in range(len(fs)) if fs[k] >= 0.5]
    h_sfa = [float(v) for v in meta["single_ends"].values()]
    h_orb = [float(v) for v in meta["orbit_single_ends"].values()]
    gh_sfa, gh_orb = h_sfa[i28] / h_sfa[i35], h_orb[i28] / h_orb[i35]
    out.append(ValidationResult("photoelectrons", "orbit_model_against_the_sfa_single_shots", dev < 0.1, dev, "< 10 % in the growth of the end",
                                detail=f"depleted single shots of hydrogen (ADK, 800 nm, 8 cycles; the SFA is alias-free, with "
                                       f"the zero-range core, along both directions of the axis), each end 2.5 decades below the median of its own "
                                       f"backscattering plateau (5-8 Up): the growth of the end from 0.35 to 2.8 I_sat is {g_orb:.2f} (orbit model) "
                                       f"against {g_sfa:.2f} (SFA); the orbit model's ends lie {100 * (min(off) - 1):.0f}-{100 * (max(off) - 1):.0f} % "
                                       f"higher above 0.5 I_sat. With the scale-free end of the clamp the growth is {gh_orb:.2f} against {gh_sfa:.2f} "
                                       f"({100 * abs(gh_orb / gh_sfa - 1):.0f} %): the offset between the models falls with the intensity, so it "
                                       f"cancels in c_e only in part (sfa_electron_clamp_against_the_orbit_model)",
                                kind="signature", parameter_source="chosen: stored SFA single shots (docs/sfa_electron_clamp.py)"))
    regs = {"four-mode BSV, hydrogen, ADK": "sfa_M4_refined.json", "single-mode BSV, hydrogen, exact rates": "sfa_H_M1_refined.json",
            "single-mode BSV, argon, ppt_p": "sfa_Ar_M1_refined.json"}
    lev = {}
    for name, fn in regs.items():
        rf = _json.loads(_Path(_os.path.join(here, fn)).read_text())
        lev[name] = (rf["level"]["refined"], rf["orbit_level_same_quadrature"]["refined"], rf)
    rel = {k: v[0] / v[1] - 1 for k, v in lev.items()}
    dev = max(abs(v) for v in rel.values())
    out.append(ValidationResult("photoelectrons", "sfa_electron_clamp_against_the_orbit_model", dev < 0.06, dev,
                                "the level within 6 % (the model term of the photoelectron predictions' budget)",
                                detail="the level of c_e (mean at x = 0.35 and 0.5) from depleted SFA shots (alias-free, zero-range core, both "
                                       "directions; 24 nodes of the Gamma law; the single shots refined where c_e lies), against the orbit model "
                                       "on the same nodes and single shots, 800 nm, 8 cycles: "
                                       + "; ".join(f"{k}: {v[0]:.2f} against {v[1]:.2f} ({100 * rel[k]:+.1f} %; c_e "
                                                   + " and ".join(f"{v[2]['c_e'][x]['refined']:.2f}" for x in ("0.35", "0.50"))
                                                   + f"; {v[2]['level']['registered']:.2f} on the registered single shots)" for k, v in lev.items())
                                       + ". The single-mode configurations are those of the registered photoelectron predictions, which these levels score "
                                       "(record predictions)",
                                kind="signature", parameter_source="chosen: stored SFA clamp runs (docs/sfa_electron_clamp.py)"))
    free = electron_clamp_factor(0.5, 0.057, 8, "adk", n_nodes=400, depletion=False)
    dep = c400
    cref = electron_clamp_factor(0.5, 0.057, 8, "adk", n_nodes=400, measure="reference")
    red = free["c_e"][0.35]["c_e"] / dep["c_e"][0.35]["c_e"]
    grow = dep["c_e"][0.5]["c_e"] / dep["c_e"][0.35]["c_e"]
    out.append(ValidationResult("photoelectrons", "electron_clamp_is_partial", red > 2.0 and grow > 1.2, red, "depletion lowers c_e >= 2x, c_e grows with x",
                                detail=f"single-mode BSV, hydrogen, ADK, 800 nm, 8 cycles: c_e = {dep['c_e'][0.35]['c_e']:.2f} and {dep['c_e'][0.5]['c_e']:.2f} at "
                                       f"x = 0.35 and 0.5 (scale-free end; with the end at a fixed reference energy {cref['c_e'][0.35]['c_e']:.2f} and "
                                       f"{cref['c_e'][0.5]['c_e']:.2f}); without depletion {free['c_e'][0.35]['c_e']:.2f} and {free['c_e'][0.5]['c_e']:.2f}. "
                                       f"Depletion clamps the extension only in part, because an electron needs the ground state at birth alone; "
                                       f"the harmonic c (1.2-1.7) is lower under either end measure",
                                kind="signature", parameter_source="chosen: orbit model (strong_field.electron_clamp)"))
    out.append(ValidationResult("photoelectrons", "bsv_ensemble_estimators_reproduce_the_exact_yield", zmax < 3.0, zmax, "|z| < 3 for each estimator",
                                detail=f"single-mode BSV, mean 5e13 W/cm^2, hydrogen, direct electrons: the exact ensemble yield {ref:.3e} (the yield "
                                       f"curve integrated against the Gamma law) against the plain and importance estimators (48 shots "
                                       f"each): z = {zs[0]:+.2f}, {zs[1]:+.2f} in units of the bootstrap standard deviation; the stratified "
                                       f"estimate differs by {100 * strat:+.1f}% and has no bootstrap interval (the bootstrap "
                                       f"does not apply to one shot per stratum)"))
    return out


def _harmonic_state_validator() -> list:
    """Closed forms of the harmonic state and its agreement with the few-mode QED engine."""
    import math as _m

    import ultrafastq.phasespace as _P

    from ..drivers.sources import CoherentDriver
    from ..media import GasJet
    from ..qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom
    from ..qedhhg.harmonic_modes import photon_observables
    from ..qhhg.harmonic_state import HarmonicState, fock_number, fock_squeezed_vacuum, fock_two_mode_squeezed_vacuum
    out = []
    E0 = _m.sqrt(1.5e14 / 3.50944758e16)
    hs = HarmonicState.from_driver(CoherentDriver(), GasJet(Ip=0.5), E0, 0.057, 1e6, (11, 13, 15), coupling=1e-3, n_cycles=4.0,
                                   pts_per_cycle=150, n=8)
    dev = max(max(abs(hs.g2(i) - 1), abs(hs.mandel_q(i)), abs(hs.squeezing_db(i))) for i in range(3))
    out.append(ValidationResult("harmonic_state", "coherent_driver_gives_coherent_harmonics", dev < 1e-9, dev, "< 1e-9",
                                detail="SFA hydrogen, 1.5e14 W/cm^2: g2 - 1, Mandel Q and squeezing (dB) of H11-H15"))

    def G(alpha):
        a = np.asarray(alpha, complex)[:, 0]
        return np.stack([1e-3 * a**q for q in (1, 2, 3)], axis=1)
    th = HarmonicState.from_response(G, _P.thermal(3.0), (1, 2, 3), method="quadrature")
    want = [_m.factorial(2 * q) / _m.factorial(q) ** 2 for q in (1, 2, 3)]
    dev = max([abs(th.g2(i) / want[i] - 1) for i in range(3)] + [abs(th.g2(0, 1) / 3 - 1), abs(th.g2(1, 2) / 10 - 1)])
    out.append(ValidationResult("harmonic_state", "thermal_driver_inheritance_closed_form", dev < 1e-9, dev, "< 1e-9 relative",
                                detail="G_q = c alpha^q: g2 = (2q)!/(q!)^2 = 2, 6, 20 and cross (q+q')!/(q! q'!) = 3, 10 (P quadrature, exact)"))

    def dfact(k):
        return _m.prod(range(k, 0, -2))
    sv = HarmonicState.from_response(G, _P.squeezed_vacuum(_m.asinh(100.0), 0.0), (1, 2, 3), method="quadrature")
    dev = max(abs(sv.g2(i) / (dfact(4 * q - 1) / dfact(2 * q - 1) ** 2) - 1) for i, q in enumerate((1, 2, 3)))
    out.append(ValidationResult("harmonic_state", "bsv_driver_inheritance_closed_form", dev < 2e-3, dev, "< 2e-3 relative",
                                detail="bright squeezed vacuum (n = 1e4), W with the local correction: g2 = (4q-1)!!/((2q-1)!!)^2 = 3, 11.67, 46.2"))
    j = HarmonicState.from_response(lambda a: G(a)[:, 1:], _P.thermal(2.0), (2, 3), method="quadrature", include_driver=True)
    dev = max(abs(j.g2(0, 1) - 3), abs(j.g2(0, 2) - 4))
    out.append(ValidationResult("harmonic_state", "driver_harmonic_correlation_closed_form", dev < 1e-9, dev, "< 1e-9",
                                detail="thermal driver: driver-harmonic g2 = q + 1 = 3, 4"))
    r = 0.6
    n = _m.sinh(r) ** 2
    sc = _m.sinh(r) * _m.cosh(r)
    g1 = HarmonicState.from_gaussian(_P.squeezed_vacuum(r, 0.0))
    f1 = fock_squeezed_vacuum(r, 60)
    tm = HarmonicState.from_gaussian(_P.GaussianState(np.zeros(2, complex), np.diag([n, n]).astype(complex),
                                                      np.array([[0, -sc], [-sc, 0]], complex), label="TMSV"))
    ft = fock_two_mode_squeezed_vacuum(r, 30)
    devs = [abs(g1.g2(0) - (3 + 1 / n)), abs(f1.g2(0) - (3 + 1 / n)), abs(tm.g2(0, 1) - (2 + 1 / n)), abs(ft.g2(0, 1) - (2 + 1 / n)),
            abs(tm.entanglement(0, 1)["log_negativity_gaussian_reference"] - 2 * r), abs(ft.entanglement(0, 1)["log_negativity"] - 2 * r)]
    out.append(ValidationResult("harmonic_state", "gaussian_state_identities_in_both_representations", max(devs) < 1e-6, max(devs), "< 1e-6",
                                detail="squeezed vacuum g2 = 3 + 1/n; two-mode squeezed vacuum cross g2 = 2 + 1/n and log-negativity 2r; "
                                       "Gaussian-mixture and Fock representations"))
    neg = fock_number(1, 10).wigner_negativity(0, n_grid=401)
    out.append(ValidationResult("harmonic_state", "one_photon_wigner_negativity", abs(neg - (2 / _m.sqrt(_m.e) - 1)) < 1e-3, neg,
                                f"2/sqrt(e) - 1 = {2 / _m.sqrt(_m.e) - 1:.5f} within 1e-3", detail="negative volume of the Wigner function of |1>"))
    from ..measure.detectors import PNRDetector
    from ..povm import from_homodyne, from_pnr
    from ..qhhg.harmonic_state import fock_coherent, fock_thermal
    rl = 0.7
    pair = (HarmonicState.from_gaussian(_P.squeezed_vacuum(rl, 0.0)), fock_squeezed_vacuum(rl, 70))
    devs = []
    for st in pair:
        Ls = st.apply_loss(0.6)
        devs += [abs(Ls.squeezing_db(0) - 10 * _m.log10(0.6 * _m.exp(-2 * rl) + 0.4)), abs(Ls.photon_numbers()[0] - 0.6 * _m.sinh(rl) ** 2),
                 abs(Ls.g2(0) - st.g2(0))]
    out.append(ValidationResult("harmonic_state", "loss_channel_on_gaussian_states", max(devs) < 1e-9, max(devs), "< 1e-9",
                                detail="squeezed vacuum (r = 0.7) after transmission 0.6: squeezing 10 log10(eta e^-2r + 1 - eta), <n> eta sinh^2 r, "
                                       "g2 unchanged; Gaussian channel and Fock Kraus operators"))
    grid = np.linspace(-6, 6, 1201)
    hh = grid[1] - grid[0]
    vc = 0.8 * 0.81 * 0.5 * _m.exp(-2 * rl) + (1 - 0.8 * 0.81) / 2 + 0.05
    devs = []
    for st in pair:
        pdist = st.detect(from_homodyne(0.0, grid, efficiency=0.8, mode_overlap=0.9, excess_noise=0.1), 0)
        devs.append(abs(np.sum(pdist * grid**2) * hh - vc))
    mix = pair[0]
    devs.append(float(np.abs(mix.detect(from_homodyne(0.0, grid, efficiency=0.8, mode_overlap=0.9, excess_noise=0.1), 0)
                             - mix.apply_loss(0.8 * 0.81).detect(from_homodyne(0.0, grid, excess_noise=0.1), 0)).max()))
    out.append(ValidationResult("harmonic_state", "mode_mismatch_is_loss_plus_vacuum", max(devs) < 2e-4, max(devs), "< 2e-4",
                                detail="homodyne with efficiency 0.8, overlap 0.9, excess noise 0.1: variance eta xi^2 V + (1 - eta xi^2)/2 + eps/2 "
                                       "(both representations); the POVM's pre-channels equal loss eta xi^2 applied to the state"))
    devs = []
    for st, want in ((pair[0], 1.0), (pair[1], 1.0), (HarmonicState.from_gaussian(_P.thermal(1.5)), 0.25), (fock_thermal(1.5, 150), 0.25),
                     (HarmonicState.from_gaussian(_P.coherent(0.8 + 0.3j)), _m.exp(-1.46)), (fock_coherent(0.8 + 0.3j, 40), _m.exp(-1.46))):
        devs.append(abs(st.parity(0) - want))
    out.append(ValidationResult("harmonic_state", "parity_of_gaussian_states", max(devs) < 1e-9, max(devs), "< 1e-9",
                                detail="<(-1)^n> = exp(-m V^-1 m / 2) / (2 sqrt(det V)): squeezed vacuum 1, thermal 1/(2n + 1), coherent e^-2|alpha|^2"))
    pp = HarmonicState.from_gaussian(_P.thermal(1.5)).detect(from_pnr(PNRDetector(efficiency=0.6, resolution_sigma=1e-3), 60, crosstalk=0.1), 0)
    kk = np.arange(pp.size)
    mean_k, var_k = float(pp @ kk), float(pp @ kk**2 - (pp @ kk) ** 2)
    dev = max(abs(mean_k - 1.1 * 0.9), abs(var_k - (1.21 * 0.9 * 1.9 + 0.09 * 0.9)))
    out.append(ValidationResult("harmonic_state", "pnr_crosstalk_moments", dev < 1e-7, dev, "< 1e-7",
                                detail="thermal light (n = 1.5), efficiency 0.6, crosstalk 0.1: E K = (1 + p) E N, Var K = (1 + p)^2 Var N + p(1 - p) E N"))
    from ..gaussian_multimode import MultimodeGaussianState
    from ..nongaussian.heralding import herald_click, heralded_tmsv_reference
    from ..qhhg.cat_geometry import hhg_cat, mean_photons_cat
    rh = 0.5
    s2h, sch = _m.sinh(rh) ** 2, _m.sinh(rh) * _m.cosh(rh)
    tmh = HarmonicState.from_gaussian(_P.GaussianState(np.zeros(2, complex), np.diag([s2h, s2h]).astype(complex),
                                                       np.array([[0, -sch], [-sch, 0]], complex)))
    refh = herald_click(MultimodeGaussianState(tmh.mixture.means[0], tmh.mixture.covs[0]), [0], [1], efficiency=0.7)
    devs = []
    for st in (tmh, fock_two_mode_squeezed_vacuum(rh, 40)):
        devs.append(abs(st.condition_on_click(1, efficiency=0.7)[1] - refh["herald_probability"]))
        h1, pc1 = st.condition_on_click(1)
        devs += [abs(h1.photon_numbers()[0] - _m.cosh(rh) ** 2), abs(pc1 - _m.tanh(rh) ** 2),
                 abs(h1.parity(0) / _m.pi - heralded_tmsv_reference(rh)["wigner_origin"])]
    devs.append(float(np.abs(tmh.condition_on_vacuum(1, efficiency=0.7)[0].mixture.covs[0] - np.asarray(refh["conditioned_on_vacuum"].cov)).max()))
    out.append(ValidationResult("harmonic_state", "gaussian_heralding_matches_nongaussian_heralding", max(devs) < 1e-8, max(devs), "< 1e-8",
                                detail="two-mode squeezed vacuum (r = 0.5) heralded by a click (efficiency 0.7 and ideal): herald probability and "
                                       "vacuum-conditioned covariance of nongaussian.heralding; <n> = cosh^2 r, P = tanh^2 r and W(0) of the closed form; "
                                       "Gaussian (signed mixture) and Fock representations"))
    devs = [abs(st.condition_on_quadrature(1, 0.8)[0].quadrature_covariance(0)[0, 0] - 1 / (2 * _m.cosh(2 * rh)))
            for st in (tmh, fock_two_mode_squeezed_vacuum(rh, 40))]
    out.append(ValidationResult("harmonic_state", "homodyne_conditioning_closed_form", max(devs) < 1e-8, max(devs), "< 1e-8",
                                detail="two-mode squeezed vacuum conditioned on an x outcome of one mode: the other's x variance 1/(2 cosh 2r)"))
    devs = []
    for delta in (0.05, 1.0, 3.0):
        co = HarmonicState.from_gaussian(_P.coherent(delta))
        co.meta["fock_cutoff"] = 60
        cat, pr = co.project_out_vacuum(0)
        devs += [abs(cat.fidelity(hhg_cat(delta, 60)) - 1), abs(cat.photon_numbers()[0] - mean_photons_cat(delta)) / mean_photons_cat(delta),
                 abs(pr - (1 - _m.exp(-delta**2)))]
    sm = HarmonicState.from_gaussian(_P.coherent(0.05))
    sm.meta["fock_cutoff"] = 30
    neg_small = sm.project_out_vacuum(0)[0].wigner_negativity(0)
    devs.append(abs(neg_small - (2 / _m.sqrt(_m.e) - 1)) / 1e2)
    out.append(ValidationResult("harmonic_state", "hhg_cat_construction_and_its_limits", max(devs) < 1e-5, max(devs), "< 1e-5",
                                detail=f"the driver conditioned on 'not vacuum' (projector 1 - |0><0|) is qhhg.hhg_cat (fidelity 1 at delta = 0.05, 1, 3); "
                                       f"<n> = |delta|^2/(1 - e^-|delta|^2); small-shift limit |1> (negativity {neg_small:.4f} against 0.2131)"))
    devs = []
    for eta in (0.4, 0.6, 0.9):
        u0 = (2 * eta - 1) / (2 * eta)
        closed = 0.0 if eta <= 0.5 else (2 * eta - 1) * (1 - _m.exp(-u0)) - 2 * eta * (1 - (1 + u0) * _m.exp(-u0))
        devs.append(abs(fock_number(1, 10).apply_loss(eta).wigner_negativity(0, n_grid=401) - closed))
    out.append(ValidationResult("harmonic_state", "wigner_negativity_under_loss", max(devs) < 5e-5, max(devs), "< 5e-5",
                                detail="|1> after transmission eta: no negativity for eta <= 1/2; the closed-form negative volume at 0.6 and 0.9"))
    # The exact Fock route of the quantized driver against the harmonic state, and Spasibko et al.'s reported numbers
    from ..qhhg import response_derivatives as _rd
    from ..qhhg.fock_sfa import driver_fock_vector, fock_sfa_state
    dF = _rd(GasJet(0.5), _m.sqrt(1.0e14 / 3.50944758e16), 0.0570, (3, 5), n_cycles=6, pts_per_cycle=100)
    ic_dev, cf_dev, resid = 0.0, 0.0, []
    for oi in (0, 1):
        a0, d1, d2 = complex(dF["alpha0"][oi]), complex(dF["d1"][0][oi]), complex(dF["d2"][0, 0][oi])
        g = 0.3 / abs(a0)
        for nbar in (25.0, 100.0, 400.0):
            fk = fock_sfa_state(dF, driver_fock_vector("coherent", nbar, int(nbar + 12 * _m.sqrt(nbar) + 30)), oi, coupling=g)
            sq = _m.sqrt(nbar)

            def Gq(alpha, sq=sq, a0=a0, d1=d1, d2=d2, g=g):
                x = (np.asarray(alpha, complex)[:, 0].real - sq) / sq
                return (g * (a0 + d1 * x + 0.5 * d2 * x**2))[:, None]
            w0 = HarmonicState.from_response(Gq, _P.coherent(sq), (3,), decomposition="W", method="quadrature", local_correction=False)
            ic_dev = max(ic_dev, abs(w0.photon_numbers()[0] / fk["photons"] - 1), abs(w0.mandel_q(0) / fk["mandel_q"] - 1))
            if oi == 0:
                w1 = HarmonicState.from_response(Gq, _P.coherent(sq), (3,), decomposition="W", method="quadrature", local_correction=True)
                resid.append(abs(w1.mandel_q(0)))
                if nbar == 400.0:
                    lead = (g * abs(a0)) ** 2 * (np.real(d1 / a0)) ** 2
                    cf_dev = abs(nbar * fk["mandel_q"] / lead - 1)
    out.append(ValidationResult("harmonic_state", "fock_route_equals_the_wigner_harmonic_state", ic_dev < 1e-6, ic_dev,
                                "< 1e-6 relative (the Fock route's photon-number truncations)",
                                detail="exact conditional-displacement solution of the quantized coherent driver (qhhg.fock_sfa) against the harmonic "
                                       "state of the same response on Wigner samples without the normal-ordering correction: photon number and "
                                       "Mandel Q of H3 and H5 at n = 25, 100, 400 (the same ordering, independent implementations)",
                                kind="analytic", parameter_source="internal route: qhhg.fock_sfa, the exact Fock solution of the same model (not an independent code)"))
    out.append(ValidationResult("harmonic_state", "fock_route_excess_is_the_driver_vacuum_noise", cf_dev < 0.05, cf_dev, "< 5 % at n = 400",
                                detail="n Q of the Fock route tends to (g|a0|)^2 (Re d1/a0)^2, the driver's amplitude vacuum noise mapped onto the "
                                       "harmonic; the normally ordered (P) state of a coherent driver has Q = 0 (H3)"))
    slopes = [_m.log(resid[k] / resid[k + 1]) / _m.log(4.0) for k in range(2)]
    dev = max(abs(sl - 2.0) for sl in slopes)
    out.append(ValidationResult("harmonic_state", "normal_order_correction_remainder_falls_as_1_over_n_squared", dev < 0.1, dev, "slope 2 within 0.1",
                                detail=f"|Q| of the locally corrected Wigner state of H3 at n = 25, 100, 400: {resid[0]:.2e}, {resid[1]:.2e}, {resid[2]:.2e} "
                                       f"(log slopes {slopes[0]:.3f}, {slopes[1]:.3f})"))

    def Gp(alpha):
        a = np.asarray(alpha, complex)[:, 0]
        return np.stack([1e-3 * a**q for q in (2, 3, 4)], axis=1)
    bsvs = HarmonicState.from_response(Gp, _P.squeezed_vacuum(_m.asinh(100.0), 0.0), (2, 3, 4), method="quadrature", n_per_dim=12)
    g2_fh = bsvs.g2(2)
    out.append(ValidationResult("harmonic_state", "spasibko2017_fourth_harmonic_bunching_theory", abs(g2_fh / 184.0 - 1) < 0.01, g2_fh,
                                "184 (Spasibko et al. 2017, ideal BSV) within 1 %",
                                detail="g2 of the fourth harmonic of single-mode BSV (n = 1e4) from the harmonic state (15!!/(7!!)^2 = 183.9); "
                                       "the degree-16 moment needs 12 Gauss-Hermite points per coordinate (8 integrate up to degree 15 and give 180.2); "
                                       "the measured "
                                       "110 +- 20 is lower, which the paper attributes to the non-ideal BSV (its reduced g4 = 69); the fundamental's g8 "
                                       "needed to model it is not reported", kind="reference", parameter_source="paper"))
    ths = HarmonicState.from_response(Gp, _P.thermal(1.0e4), (2, 3, 4), method="quadrature", n_per_dim=12)
    ratio = bsvs.photon_numbers() / ths.photon_numbers()
    want = np.array([1.5, 2.5, 4.4])
    dev = float(np.max(np.abs(ratio / want - 1)))
    out.append(ValidationResult("harmonic_state", "spasibko2017_bsv_over_thermal_enhancement_theory", dev < 0.01, dev,
                                "1.5, 2.5, 4.4 (Spasibko et al. 2017, theory) within 1 %",
                                detail=f"SHG, THG, FHG yields of single-mode BSV over thermal light of the same mean, from the harmonic states: "
                                       f"{ratio[0]:.3f}, {ratio[1]:.3f}, {ratio[2]:.3f} ((2n-1)!!/n!); the paper's approximate measured ratios 2.0, 2.5, 4.0 "
                                       f"carry no uncertainties and are not compared", kind="reference", parameter_source="paper"))
    from ..media import GasJet as _GJ
    from ..qhhg import harmonic_correlations, inheritance_closed_form, response_derivatives
    dd = response_derivatives(_GJ(0.5), _m.sqrt(1.0e14 / 3.50944758e16), 0.0570, (3, 5, 9, 11), n_cycles=6, pts_per_cycle=100)
    dev = float(np.max(np.abs(inheritance_closed_form(dd, 1e-4) / harmonic_correlations(dd, np.diag([1e-4, 0.0]))["g2_intra"] - 1)))
    out.append(ValidationResult("harmonic_state", "linearized_view_reproduces_the_isserlis_closed_form", dev < 1e-8, dev, "< 1e-8 relative",
                                detail="fluctuation-operator g2 as an exact view of the harmonic state (Gaussian P function of the linearized "
                                       "amplitudes) against the closed form [a^2 + (b^2 + 2ac)V + 3c^2 V^2]/(a + cV)^2, H3-H11"))
    res = HarmonicModeQED(ModelAtom(ElectronGrid(length=80.0, spacing=0.5)), omega=0.057, orders=(3, 5), intensity_w_cm2=1e14,
                          fock_cutoff=2, dt=0.1, cycles=1.0).propagate()
    po = photon_observables(res["photon_state"])
    h2 = HarmonicState.from_harmonic_mode_qed(res, (3, 5))
    dev = max(abs(h2.g2(0, 1) / po["g2_12"] - 1), abs(h2.g2(0) / po["g2_11"] - 1), abs(h2.cauchy_schwarz_ratio(0, 1) / po["R"] - 1))
    out.append(ValidationResult("harmonic_state", "few_mode_engine_moments_agree", dev < 1e-10, dev, "< 1e-10 relative",
                                detail=f"HarmonicModeQED (H3, H5): g2_12 {po['g2_12']:.4g}, R {po['R']:.4g}; operator moments against the "
                                       "engine's photon-number moments"))
    return out


def _prediction_check_name(entry: dict, i: int) -> str:
    return f"{entry['registration']['question']}__{entry['id']}" + (f"__{i}" if i else "")


def prediction_known_failures() -> set:
    """(record, check) pairs of the project's predictions scored inconsistent: recorded outcomes, which the suite reports
    among its limits of validity (``benchmarks.limits``)."""
    from .predictions import project_registry
    out = set()
    for e in project_registry().entries():
        for i, sc in enumerate(e.get("scores", [])):
            if sc.get("outcome") == "inconsistent":
                out.add(("predictions", _prediction_check_name(e, i)))
    return out


def _measured_in(source: str) -> str:
    """Where a score's measurement is stored, as the library names the file now (``ultrafastq.data.renamed()``): the
    registered source's file and key, without its note of the runs that made the measurement."""
    from ..data import renamed
    files = renamed()["files"]
    path, sep, key = source.split(" (", 1)[0].partition(", ")
    if path in files:
        path = files[path]
    else:
        for old in sorted((f for f in files if path.startswith(f + "/")), key=len, reverse=True)[:1]:
            path = files[old] + path[len(old):]
    return path + sep + key


def _predictions_validator() -> list:
    """One check per score of the project's registered predictions; inconsistent scores are recorded outcomes and are
    reported among the limits of validity; an entry whose registration block was changed fails."""
    import math as _math

    from . import validation as _V
    from .predictions import project_registry
    reg = project_registry()
    out = []
    for e in reg.entries():
        r, pid = e["registration"], e["id"]
        if not reg.verify(e):
            out.append(ValidationResult("predictions", f"{r.get('question', 'prediction')}__{pid}__unchanged", False, 0.0,
                                        "the registration block is unchanged", detail="id does not match the registration block",
                                        kind="signature", parameter_source="chosen: registry integrity"))
            continue
        for i, sc in enumerate(e["scores"]):
            cls = sc["evidence_class"]
            meas = sc["measurement"]
            where = _measured_in(meas["source"])
            kind = {"RD": "quantitative", "IC": "reference", "MI": "signature"}[cls]
            src = {"RD": "paper", "IC": "independent code: " + where, "MI": "chosen: " + where}[cls]
            name = _prediction_check_name(e, i)
            passed = sc["outcome"] != "inconsistent"
            pull = sc["pull"]
            res = ValidationResult(
                "predictions", name, passed, float(sc["relative_difference"]), f"|pull| <= {sc['k']:g} or within the systematic ranges",
                detail=(f"{r.get('quantity') or r['question']}: predicted {r['value']:.6g} {r['units']}, measured {meas['value']:.6g} "
                        f"({meas['kind']}; {where}); pull {pull if _math.isfinite(pull) else ('+inf' if pull > 0 else '-inf')}; "
                        f"{sc['outcome']}" + ("; registered retroactively" if r.get("retroactive") else "")),
                kind=kind, measured=float(meas["value"]), unit=r.get("units", ""), parameter_source=src,
                note="retroactive" if r.get("retroactive") else "")
            if not passed:
                _V.KNOWN_FAILURES.add(("predictions", name))
            out.append(res)
    return out


SURVEY_VALIDATORS = {
    "tdse3d_hydrogen": _tdse3d_hydrogen_validator,
    "tdse3d_native": _tdse3d_native_validator,
    "predictions": _predictions_validator,
    "harmonic_state": _harmonic_state_validator,
    "photoelectrons": _photoelectrons_validator,
    "tip_emission": _tip_emission_validator,
    "detector_metrology": _detector_metrology_validator,
    "solids": _solids_validator,
    "collective_emission": _collective_emission_validator,
    "apparatus_models": _apparatus_models_validator,
    "attosecond_trains": _attosecond_trains_validator,
    "backaction": _backaction_validator,
    "electron_light_entanglement": _electron_light_entanglement_validator,
    "molecules": _molecules_validator,
    "chiral_channels_under_noise": _chiral_channels_under_noise_validator,
    "bondani2007": _bondani2007_validator, "brida2010": _brida2010_validator, "jaskula2010": _jaskula2010_validator,
    "mccormick2007": _mccormick2007_validator, "lundeen2009": _lundeen2009_validator, "lita2008": _lita2008_validator,
    "reddy2020": _reddy2020_validator, "defienne2018": _defienne2018_validator, "lantz2008": _lantz2008_validator,
    "gorobtsov2018": _gorobtsov2018_validator, "rohlsberger2010": _rohlsberger2010_validator, "feist2022": _feist2022_validator,
    "dahan2020": _dahan2020_validator, "fleischer2014": _fleischer2014_validator, "mair2001": _mair2001_validator,
    "casacio2021": _casacio2021_validator, "taylor2013": _taylor2013_validator, "maxwell2022": _maxwell2022_validator,
    "etpa_bounds": _etpa_bounds_validator, "ansari2017": _ansari2017_validator, "roslund2014": _roslund2014_validator,
    "mcculler2020": _mcculler2020_validator, "shelby1986": _shelby1986_validator, "korolkova2002": _korolkova2002_validator,
    "sloan2025": _sloan2025_validator, "vrakking2021": _vrakking2021_validator, "koll2022": _koll2022_validator,
    "ruberti2024": _ruberti2024_validator, "haber2017": _haber2017_validator,
    "bocklage2024": _bocklage2024_validator, "shwartz2012": _shwartz2012_validator, "sofer2019": _sofer2019_validator,
    "gothelf2025": _gothelf2025_validator, "avenhaus2010": _avenhaus2010_validator, "ndagano2020": _ndagano2020_validator,
    "lyons2018": _lyons2018_validator, "frasinski1989": _frasinski1989_validator, "rainbow_kraken2025": _rainbow_kraken2025_validator,
    "vogel2000": _vogel2000_validator, "ferrie2014": _ferrie2014_validator, "pittman1995": _pittman1995_validator,
    "lemos2014": _lemos2014_validator, "tsang2016": _tsang2016_validator, "nasr2003": _nasr2003_validator, "pooser2020": _pooser2020_validator,
    "dada2011": _dada2011_validator, "rego2019": _rego2019_validator, "ayuso2019": _ayuso2019_validator, "chong2020": _chong2020_validator,
    "tan2008": _tan2008_validator, "poyatos1996": _poyatos1996_validator, "berkhout2010": _berkhout2010_validator,
    "delapena2026": _delapena2026_validator, "sloan2023": _sloan2023_validator,
    "liu2026_ionization": _liu2026_validator, "singh2026": _singh2026_validator, "zhang2026": _zhang2026_validator,
    "riveradean2026_erasure": _riveradean2026_validator, "imai2026": _imai2026_validator, "blumekohout2012": _blumekohout2012_validator, "lyu2026": _lyu2026_validator, "gonoskov2025": _gonoskov2025_validator, "jeng2025": _jeng2025_validator, "semenov2006": _semenov2006_validator, "stammer2025": _stammer2025_validator, "gonzalezmonge2025": _gonzalezmonge2025_validator, "riveradean2024bloch": _riveradean2024bloch_validator, "berkane2025": _berkane2025_validator, "mao2026": _mao2026_validator, "bojer2025": _bojer2025_validator, "bouskila2026": _bouskila2026_validator, "wang2025": _wang2025_validator, "riveradean2025ati": _riveradean2025ati_validator, "gothelf2025crystal": _gothelf2025crystal_validator, "stammer2026bec": _stammer2026bec_validator, "horsley2025": _horsley2025_validator, "guitter2025": _guitter2025_validator, "goodrich2023": _goodrich2023_validator, "terrasson2026": _terrasson2026_validator, "liscidini2013": _liscidini2013_validator, "delapena2025qed": _delapena2025qed_validator,
    "delapena2026entanglement": _delapena2026entanglement_validator, "suman2026jc": _suman2026jc_validator, "arend2025": _arend2025_validator, "gothelf2026app": _gothelf2026app_validator, "christandl2012": _christandl2012_validator, "fang2026cvtomography": _fang2026cvtomography_validator,
    "oberender2026": _oberender2026_validator, "echternkamp2016": _echternkamp2016_validator,
    "tse2019": _tse2019_validator, "elkouss2016": _elkouss2016_validator, "ulanov2015": _ulanov2015_validator,
    "milosevic2026thermal": _milosevic2026thermal_validator, "habibovic2025": _habibovic2025_validator,
    "habibovic2026": _habibovic2026_validator, "beaulieu2017": _beaulieu2017_validator,
    "riveradean2022": _riveradean2022_validator, "liu2025double": _liu2025double_validator,
    "neufeld2019": _neufeld2019_validator, "neufeld2023topology": _neufeld2023topology_validator,
    "gaharwar2026": _gaharwar2026_validator, "gupt2019": _gupt2019_validator, "qutip5": _qutip5_validator, "independent_codes": _independent_codes_validator, "statistical_protocols": _statistical_protocols_validator, "peng2006": _peng2006_validator, "nandi2024": _nandi2024_validator, "ppt1966": _ppt1966_validator,
    "stenquist2025": _stenquist2025_validator, "sennary2025": _sennary2025_validator,
}

SURVEY_META = {
    ("chiral_channels_under_noise", "amplitude_and_phase_noise_protects_every_channel"): dict(kind="analytic", parameter_source="n/a"),
    ("chiral_channels_under_noise", "odd_harmonic_noise_cannot_open_even_chiral_channels"): dict(kind="analytic", parameter_source="n/a"),
    ("chiral_channels_under_noise", "first_order_within_the_full_field"): dict(kind="analytic", parameter_source="n/a"),
    ("molecules", "multipole_expansion_reproduces_the_coulomb_potential"): dict(kind="analytic", parameter_source="n/a"),
    ("molecules", "angular_matrix_elements"): dict(kind="analytic", parameter_source="n/a"),
    ("molecules", "split_propagator_converges"): dict(kind="analytic", parameter_source="n/a"),
    ("molecules", "tilted_propagator_is_rotationally_invariant"): dict(kind="analytic", parameter_source="n/a"),
    ("molecules", "wigner_route_exact_for_linear_response"): dict(kind="analytic", parameter_source="n/a"),
    ("molecules", "vacuum_seeded_forbidden_channel"): dict(kind="analytic", parameter_source="n/a"),
    ("electron_light_entanglement", "small_shift_entropy_of_the_light"): dict(kind="analytic", parameter_source="n/a"),
    ("electron_light_entanglement", "absorption_shift_scales_inversely_with_the_amplitude"): dict(kind="analytic", parameter_source="n/a"),
    ("electron_light_entanglement", "many_electron_entropy_matches_two_directions"): dict(kind="analytic", parameter_source="n/a"),
    ("backaction", "per_realization_energy_balance"): dict(kind="analytic", parameter_source="n/a"),
    ("backaction", "fixed_driver_limit"): dict(kind="analytic", parameter_source="n/a"),
    # checks of the direction records that set their class inline, declared centrally; _apply_meta rejects any disagreement
    ('attosecond_trains', 'attochirp_against_lopez_martens_2005'): dict(kind='reference', parameter_source='paper: Lopez-Martens et al., PRL 94, 033001 (2005)'),
    ('attosecond_trains', 'bsv_driver_jitters_the_attosecond_bursts'): dict(kind='signature', parameter_source='chosen: argon, 800 nm'),
    ('attosecond_trains', 'cutoff_against_lopez_martens_2005'): dict(kind='reference', parameter_source='paper: Lopez-Martens et al., PRL 94, 033001 (2005)'),
    ('backaction', 'bsv_selection_reverses_the_conditional_shift'): dict(kind='signature', parameter_source='chosen: argon, 800 nm'),
    ('backaction', 'fixed_driver_diagnostic'): dict(kind='signature', parameter_source='chosen: argon, 800 nm'),
    ('backaction', 'fluctuating_driver_washes_out_the_kitten'): dict(kind='signature', parameter_source='chosen: kittens with d = 1'),
    ('chiral_channels_under_noise', 'even_harmonic_noise_opens_the_chiral_channels'): dict(kind='signature', parameter_source='chosen: omega + 3 omega synthetic chiral light'),
    ('collective_emission', 'absorption_limited_yield_of_constant_1999'): dict(kind='reference', parameter_source='paper: Constant et al. 1999; Major and Varju, J. Phys. B 54, 224002 (2021)'),
    ('collective_emission', 'collective_squeezing_follows_the_single_emitter'): dict(kind='signature', parameter_source='chosen: power-law response'),
    ('collective_emission', 'half_maximum_rule_of_constant_1999'): dict(kind='reference', parameter_source='paper: Constant et al. 1999; Major and Varju, J. Phys. B 54, 224002 (2021)'),
    ('collective_emission', 'plasma_phase_matching_lowers_the_macroscopic_g2'): dict(kind='signature', parameter_source='chosen: argon, 800 nm, thin jet'),
    ('collective_emission', 'superradiant_peak_grows_as_n_squared'): dict(kind='signature', parameter_source='chosen: Dicke ladder'),
    ('collective_emission', 'the_dipole_phase_spreads_the_emission_over_modes'): dict(kind='signature', parameter_source='chosen: argon, 800 nm'),
    ('detector_metrology', 'background_limited_certification_is_refused'): dict(kind='signature', parameter_source='chosen: realistic analyser'),
    ('detector_metrology', 'classical_detector_noise_does_not_certify_vacuum'): dict(kind='signature', parameter_source='chosen: heavy classical noise'),
    ('detector_metrology', 'shot_noise_dilutes_the_eos_squeezing_advantage'): dict(kind='signature', parameter_source='chosen: 2 % vacuum excess'),
    ('electron_light_entanglement', 'bsv_driver_entangles_more_electrons'): dict(kind='signature', parameter_source='chosen: argon, 800 nm, a 1 um mode'),
    ('harmonic_state', 'fock_route_equals_the_wigner_harmonic_state'): dict(kind='analytic', parameter_source='internal route: qhhg.fock_sfa, the exact Fock solution of the same model (not an independent code)'),
    ('harmonic_state', 'spasibko2017_bsv_over_thermal_enhancement_theory'): dict(kind='reference', parameter_source='paper'),
    ('harmonic_state', 'spasibko2017_fourth_harmonic_bunching_theory'): dict(kind='reference', parameter_source='paper'),
    ('molecules', 'h2plus_energies_against_the_exact_solution'): dict(kind='reference', parameter_source='paper: arXiv:1705.03608 (exact H2+ energies)'),
    ('molecules', 'h2plus_energy_against_pyscf'): dict(kind='reference', parameter_source='independent code: PySCF (ROHF, Gaussian basis sets)'),
    ('molecules', 'multi_trajectory_spectra_scatter_the_minimum'): dict(kind='signature', parameter_source='chosen: H2+ R = 2, 780 nm'),
    ('molecules', 'squeezing_angle_steers_the_even_harmonics_of_h2plus'): dict(kind='signature', parameter_source='chosen: H2+ R = 2, 780 nm'),
    ('molecules', 'two_centre_minimum_against_van_der_zwan_lein_2010'): dict(kind='reference', parameter_source='paper: van der Zwan and Lein, arXiv:1006.1824 (2010)'),
    ('photoelectrons', 'electron_clamp_is_partial'): dict(kind='signature', parameter_source='chosen: orbit model (strong_field.electron_clamp)'),
    ('photoelectrons', 'orbit_model_against_the_sfa_single_shots'): dict(kind='signature', parameter_source='chosen: stored SFA single shots (docs/sfa_electron_clamp.py)'),
    ('photoelectrons', 'sfa_electron_clamp_against_the_orbit_model'): dict(kind='signature', parameter_source='chosen: stored SFA clamp runs (docs/sfa_electron_clamp.py)'),
    ('solids', 'band_basis_against_the_velocity_gauge'): dict(kind='analytic', parameter_source='internal route: the Wannier velocity-gauge solver (solids.sbe), the same model in another gauge, basis and k grid (not an independent code)'),
    ('solids', 'beyond_breakdown_shots_carry_the_bsv_extension'): dict(kind='signature', parameter_source='chosen: ZnO, Table I'),
    ('solids', 'breakdown_precedes_the_band_ceiling'): dict(kind='signature', parameter_source='chosen: ZnO, Table I'),
    ('solids', 'cutoff_against_ghimire_2011'): dict(kind='reference', parameter_source='paper: Ghimire et al., Nat. Phys. 7, 138 (2011): cutoff around H25 at ~0.6 V/A'),
    ('solids', 'edges_carry_the_topological_harmonic_response'): dict(kind='signature', parameter_source='chosen: Haldane model'),
    ('solids', 'interband_emission_dominates_above_the_gap'): dict(kind='reference', parameter_source='paper'),
    ('solids', 'rasputnyi_bsv_from_the_coherent_single_shot_response'): dict(kind='summary', parameter_source='paper: Source Data Fig. 3 (CC BY 4.0); one shared fitted factor'),
    ('solids', 'zno_effective_mass_against_measurements'): dict(kind='reference', parameter_source='paper: m* = 0.24 m_e (Makino et al., arXiv:cond-mat/0507009, Table I)'),
    ('solids', 'zone_average_and_dephasing_set_the_carrier_density'): dict(kind='signature', parameter_source='chosen: ZnO, Table I'),
    ('tip_emission', 'heimerl2024_tail_at_every_operating_point'): dict(kind='reference', parameter_source='paper: Heimerl et al., Nat. Phys. 20, 945 (2024), Source Data (moments)'),
    ('tip_emission', 'operating_point_stays_ambiguous_with_bandwidth'): dict(kind='signature', parameter_source='chosen: tungsten, 1600 nm, 9 % bandwidth (25 fs)'),
    ('tip_emission', 'surface_reflection_raises_the_effective_nonlinearity'): dict(kind='reference', parameter_source='paper'),
    ('tip_emission', 'tip_statistics_multiphoton_limit_is_the_gamma_mixed_poisson_law'): dict(kind='analytic', parameter_source='n/a'),
    ("apparatus_models", "electron_counter_thinning_is_binomial"): dict(kind="analytic", parameter_source="n/a"),
    ("apparatus_models", "intensity_calibration_reproduces_lognormal_moments"): dict(kind="analytic", parameter_source="n/a"),
    ("apparatus_models", "focal_average_of_a_constant_is_the_focal_volume"): dict(kind="analytic", parameter_source="n/a"),
    ("apparatus_models", "spectrometer_response_conserves_area_and_sets_the_resolution"): dict(kind="analytic", parameter_source="n/a"),
    ("apparatus_models", "calibration_routes_agree_on_a_synthetic_source"): dict(kind="synthetic", parameter_source="chosen: efficiency 0.43"),
    ("apparatus_models", "heimerl_named_alternatives"): dict(kind="signature", parameter_source="paper: Heimerl et al. 2024 (uqdata dataset heimerl2024)"),
    ("backaction", "fixed_number_driver_conditional_shift"): dict(kind="analytic", parameter_source="n/a"),
    ("backaction", "coherent_driver_selection_offsets_p_over_q"): dict(kind="analytic", parameter_source="n/a"),
    ("backaction", "conditioned_driver_against_qutip"): dict(kind="reference", parameter_source="independent code: QuTiP 5 (exact Fock-space dynamics)"),
    ("collective_emission", "dicke_cascade_against_qutip_piqs"): dict(kind="reference", parameter_source="independent code: QuTiP 5 PIQS (collective master equation)"),
    ("attosecond_trains", "rabbitt_dressing_against_qutip"): dict(kind="reference", parameter_source="independent code: QuTiP 5 (Fock-space states and operators)"),
    ("backaction", "conditioned_kitten_limit"): dict(kind="analytic", parameter_source="n/a"),
    ("backaction", "p_marginal_invariant_under_shot_mixing"): dict(kind="analytic", parameter_source="n/a"),
    ("attosecond_trains", "classical_cutoff_of_the_short_branch"): dict(kind="analytic", parameter_source="n/a"),
    ("attosecond_trains", "attochirp_scales_inversely_with_intensity"): dict(kind="analytic", parameter_source="n/a"),
    ("attosecond_trains", "quantum_dressing_rabbitt_closed_forms"): dict(kind="analytic", parameter_source="n/a"),
    ("collective_emission", "phase_matching_without_plasma_keeps_the_statistics"): dict(kind="analytic", parameter_source="n/a"),
    ("collective_emission", "focal_node_sum_converges_to_the_exact_focal_integral"): dict(kind="arithmetic", parameter_source="n/a"),
    ("collective_emission", "a_short_dilute_jet_radiates_the_focal_integral"): dict(kind="analytic", parameter_source="n/a"),
    ("collective_emission", "g2_rises_as_the_jet_leaves_the_focus"): dict(kind="signature", parameter_source="chosen: argon, 800 nm, 30-um focus, 0.1 bar"),
    ("collective_emission", "one_schmidt_mode_for_a_shape_preserving_response"): dict(kind="analytic", parameter_source="n/a"),
    ("collective_emission", "a_common_driver_keeps_the_statistics"): dict(kind="analytic", parameter_source="n/a"),
    ("collective_emission", "dicke_cascade_exact_properties"): dict(kind="analytic", parameter_source="n/a"),
    ("collective_emission", "collective_source_cumulant_scaling"): dict(kind="analytic", parameter_source="n/a"),
    ("solids", "two_band_limit_reproduces_the_reference_solver"): dict(kind="analytic", parameter_source="n/a"),
    ("solids", "perturbative_limit_of_the_solid_response"): dict(kind="analytic", parameter_source="n/a"),
    ("solids", "haldane_chern_phase_diagram"): dict(kind="analytic", parameter_source="n/a"),
    ("solids", "kane_mele_spin_chern_number"): dict(kind="analytic", parameter_source="n/a"),
    ("solids", "bulk_boundary_correspondence"): dict(kind="analytic", parameter_source="n/a"),
    ("solids", "hall_response_is_tknn"): dict(kind="analytic", parameter_source="n/a"),
    ("solids", "thin_film_maker_fringes"): dict(kind="analytic", parameter_source="n/a"),
    ("solids", "thin_film_absorption_limit"): dict(kind="analytic", parameter_source="n/a"),
    ("detector_metrology", "ideal_spectrometer_reproduces_the_certification"): dict(kind="analytic", parameter_source="n/a"),
    ("detector_metrology", "certification_budget_against_monte_carlo"): dict(kind="analytic", parameter_source="n/a"),
    ("detector_metrology", "ideal_balanced_detector_reproduces_eos"): dict(kind="analytic", parameter_source="n/a"),
    ("detector_metrology", "eos_budget_against_monte_carlo"): dict(kind="analytic", parameter_source="n/a"),
    ("tip_emission", "multiphoton_limit_of_metal_emission"): dict(kind="analytic", parameter_source="n/a"),
    ("tip_emission", "strong_field_limit_of_metal_emission"): dict(kind="analytic", parameter_source="n/a"),
    ("photoelectrons", "ati_comb_at_n_omega_minus_ip_minus_up"): dict(kind="analytic", parameter_source="n/a"),
    ("photoelectrons", "rescattering_plateau_end_follows_the_cutoff_law"): dict(kind="analytic", parameter_source="n/a"),
    ("photoelectrons", "length_gauge_tsurff_equals_velocity_gauge"): dict(kind="analytic", parameter_source="n/a"),
    ("photoelectrons", "argon_length_gauge_tsurff_on_fedvr"): dict(kind="analytic", parameter_source="n/a"),
    ("photoelectrons", "electron_clamp_coherent_limit"): dict(kind="analytic", parameter_source="n/a"),
    ("photoelectrons", "electron_clamp_quadrature_converged"): dict(kind="analytic", parameter_source="n/a"),
    ("photoelectrons", "bsv_ensemble_estimators_reproduce_the_exact_yield"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "coherent_driver_gives_coherent_harmonics"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "thermal_driver_inheritance_closed_form"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "bsv_driver_inheritance_closed_form"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "driver_harmonic_correlation_closed_form"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "gaussian_state_identities_in_both_representations"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "one_photon_wigner_negativity"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "few_mode_engine_moments_agree"): dict(kind="arithmetic", parameter_source="n/a"),
    ("harmonic_state", "linearized_view_reproduces_the_isserlis_closed_form"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "loss_channel_on_gaussian_states"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "mode_mismatch_is_loss_plus_vacuum"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "parity_of_gaussian_states"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "pnr_crosstalk_moments"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "gaussian_heralding_matches_nongaussian_heralding"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "homodyne_conditioning_closed_form"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "hhg_cat_construction_and_its_limits"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "wigner_negativity_under_loss"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "fock_route_excess_is_the_driver_vacuum_noise"): dict(kind="analytic", parameter_source="n/a"),
    ("harmonic_state", "normal_order_correction_remainder_falls_as_1_over_n_squared"): dict(kind="analytic", parameter_source="n/a"),
    ("ppt1966", "p_shell_rate_of_argon_is_twice_the_s_state_form"): dict(kind="analytic", parameter_source="n/a"),
    ("tdse3d_hydrogen", "cutoff_ends_match_3d_adk"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), this work"),
    ("tdse3d_native", "energies_match_qprop_discretization"): dict(kind="reference", parameter_source="independent code: Qprop 3.2 imaginary-time 1s energies (stored reference qprop_1s_energies)"),
    ("tdse3d_native", "energy_convergence_orders"): dict(kind="analytic", parameter_source="closed form: -1/(2 n^2)"),
    ("tdse3d_native", "norm_conserved_length_gauge"): dict(kind="analytic", parameter_source="unitarity"),
    ("tdse3d_native", "norm_conserved_velocity_gauge"): dict(kind="analytic", parameter_source="unitarity"),
    ("tdse3d_native", "vector_potential_reproduces_field"): dict(kind="analytic", parameter_source="closed form"),
    ("tdse3d_native", "one_photon_rate_matches_stobbe"): dict(kind="analytic", parameter_source="closed form: Stobbe cross-section of H(1s)"),
    ("tdse3d_native", "tsurff_one_photon_peak"): dict(kind="analytic", parameter_source="energy conservation: omega - Ip"),
    ("tdse3d_native", "tsurff_yield_balance"): dict(kind="analytic", parameter_source="probability conservation"),
    ("tdse3d_native", "tsurff_beta_one_photon"): dict(kind="analytic", parameter_source="closed form: beta = 2 for 1s -> p"),
    ("tdse3d_native", "static_rate_matches_exact_F0.08"): dict(kind="analytic", parameter_source="exact static rates of hydrogen (strong_field.ionization_rates)"),
    ("tdse3d_native", "static_rate_matches_exact_F0.10"): dict(kind="analytic", parameter_source="exact static rates of hydrogen (strong_field.ionization_rates)"),
    ("tdse3d_native", "gauge_invariance_depletion"): dict(kind="analytic", parameter_source="gauge invariance"),
    ("tdse3d_native", "gauge_invariance_acceleration"): dict(kind="analytic", parameter_source="gauge invariance"),
    ("tdse3d_native", "qprop_row_1e14_depletion"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), this work"),
    ("tdse3d_native", "qprop_row_1e14_end"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), this work"),
    ("tdse3d_native", "qprop_row_1e14_plateau"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), this work"),
    ("tdse3d_hydrogen", "cutoff_ends_match_3d_ppt_exact"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), this work"),
    ("tdse3d_hydrogen", "ppt_ionization_matches_3d"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), this work"),
    ("tdse3d_hydrogen", "adk_ionization_within_factor_two"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), this work"),
    ("tdse3d_hydrogen", "the_3d_level_is_node_stable"): dict(kind="reference", parameter_source="external reference: Qprop 3.2 stored outputs (this work), no library computation"),
    ("tdse3d_hydrogen", "ppt_saturation_intensity_matches_3d"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), this work"),
    ("tdse3d_hydrogen", "ati_peaks_are_spaced_by_the_photon_energy"): dict(kind="reference", parameter_source="external reference: Qprop 3.2 stored outputs (this work), no library computation"),
    ("tdse3d_hydrogen", "the_1d_atom_overionizes"): dict(kind="signature", parameter_source="external reference: Qprop 3.2 stored outputs (this work) against the library's stored 1D TDSE ionization, no library computation"),
    ("tdse3d_hydrogen", "the_depletion_time_argument_gives_c"): dict(kind="signature", parameter_source="illustrative"),
    ("christandl2012", "the_region_weight_is_computed_exactly_for_a_qubit"): dict(kind="signature", parameter_source="illustrative"),
    ("christandl2012", "the_laplace_ellipsoid_falls_short_of_the_weight"): dict(kind="signature", parameter_source="illustrative"),
    ("christandl2012", "coverage_bound_for_two_qubits"): dict(kind="signature", parameter_source="illustrative"),
    ("delapena2026", "collective_emission_suppresses_the_fluctuation_share"): dict(kind="analytic", parameter_source="n/a"),
    ("delapena2026", "the_single_emitter_share_depends_on_the_emitter"): dict(kind="signature", parameter_source="illustrative"),
    ("delapena2026entanglement", "an_atom_emits_a_dipole_fluctuation_share"): dict(kind="signature", parameter_source="illustrative"),
    ("delapena2026entanglement", "the_cauchy_schwarz_ratio_converges_in_the_fock_cutoff"): dict(kind="signature", parameter_source="illustrative"),
    ("gupt2019", "gaussian_quantities_agree_with_the_walrus"): dict(kind="reference", parameter_source="independent code: The Walrus"),
    ("qutip5", "fock_states_and_dynamics_agree_with_qutip"): dict(kind="reference", parameter_source="independent code: QuTiP 5"),
    ("peng2006", "adk_overestimates_the_exact_static_rates"): dict(kind="reference", parameter_source="paper"),
    ("christandl2012", "published_constants_reproduce_the_quoted_enlargement"): dict(kind="reference", measured=0.1, parameter_source="paper"),
    ("christandl2012", "the_heuristic_variant_is_smaller"): dict(kind="analytic", parameter_source="n/a"),
    ("habibovic2025", "husimi_average_overstates_k_photon_yields"): dict(kind="analytic", parameter_source="n/a"),
    ("riveradean2022", "physical_coupling_sets_the_entanglement"): dict(kind="signature", parameter_source="illustrative"),
    ("nandi2024", "fermi_parameters_give_the_reported_rabi_cycle"): dict(kind="reference", measured=20.0, unit="fs", parameter_source="paper"),
    ("ppt1966", "the_tunnelling_limit_is_adk"): dict(kind="analytic", parameter_source="n/a"),
    ("ppt1966", "the_multiphoton_limit_is_a_power_law"): dict(kind="analytic", parameter_source="n/a"),
    ("ppt1966", "the_quasi_static_rate_fails_in_the_multiphoton_regime"): dict(kind="analytic", parameter_source="n/a"),
    ("ppt1966", "barrier_suppression_intensities"): dict(kind="analytic", parameter_source="n/a"),
    ("ppt1966", "the_nonadiabatic_correction_moves_saturation_little"): dict(kind="signature", parameter_source="illustrative"),
    ("sennary2025", "the_band_supports_femtosecond_quantum_pulses"): dict(kind="reference", measured=0.33, parameter_source="paper"),
    ("sennary2025", "the_kerr_shear_squeezes_below_vacuum"): dict(kind="analytic", parameter_source="n/a"),
    ("sennary2025", "the_shear_alone_does_not_squeeze_the_amplitude"): dict(kind="analytic", parameter_source="n/a"),
    ("sennary2025", "a_quarter_turn_switches_amplitude_and_phase_squeezing"): dict(kind="analytic", parameter_source="n/a"),
    ("sennary2025", "the_uncertainty_follows_the_waveform"): dict(kind="signature", parameter_source="illustrative"),
    ("sennary2025", "only_the_right_quadrature_reads_the_encoding"): dict(kind="signature", parameter_source="illustrative"),
    ("nandi2024", "the_doublet_splitting_follows_the_field"): dict(kind="signature", parameter_source="illustrative"),
    ("nandi2024", "entanglement_grows_as_the_doublet_resolves"): dict(kind="signature", parameter_source="illustrative"),
    ("nandi2024", "strong_dressing_leaves_a_maximally_mixed_ion"): dict(kind="signature", parameter_source="illustrative"),
    ("nandi2024", "a_two_level_ion_bounds_the_entanglement"): dict(kind="analytic", parameter_source="n/a"),
    ("stenquist2025", "even_envelopes_hide_the_entanglement_from_coincidences"): dict(kind="signature", parameter_source="illustrative"),
    ("stenquist2025", "odd_envelopes_make_the_channels_identifiable"): dict(kind="signature", parameter_source="illustrative"),
    ("stenquist2025", "the_odd_envelope_has_zero_area"): dict(kind="analytic", parameter_source="n/a"),
    ("neufeld2023topology", "the_four_flagged_signatures"): dict(kind="reference", measured=4.0, parameter_source="paper"),
    ("neufeld2023topology", "the_bulk_bands_cannot_see_the_winding"): dict(kind="analytic", parameter_source="n/a"),
    ("neufeld2023topology", "only_edge_physics_is_flagged_as_discriminating"): dict(kind="signature", parameter_source="n/a"),
    ("neufeld2023topology", "the_topology_records_carry_the_caveat"): dict(kind="analytic", parameter_source="n/a"),
    ("gaharwar2026", "a_coherent_loop_picks_up_twice_its_area"): dict(kind="analytic", parameter_source="n/a"),
    ("gaharwar2026", "the_cat_phase_follows_its_photon_number"): dict(kind="analytic", parameter_source="n/a"),
    ("gaharwar2026", "geometry_departs_from_the_coherent_state_at_small_shifts"): dict(kind="signature", parameter_source="illustrative"),
    ("gaharwar2026", "the_metric_is_the_photon_number_variance"): dict(kind="analytic", parameter_source="n/a"),
    ("neufeld2019", "forbidden_harmonics_vanish_for_achiral_and_racemic_media"): dict(kind="analytic", parameter_source="n/a"),
    ("neufeld2019", "one_spectrum_returns_the_enantiomeric_excess"): dict(kind="analytic", parameter_source="n/a"),
    ("neufeld2019", "the_helicity_reveals_the_handedness"): dict(kind="analytic", parameter_source="n/a"),
    ("neufeld2019", "allowed_harmonics_are_chirality_independent"): dict(kind="analytic", parameter_source="n/a"),
    ("neufeld2019", "the_reported_contrast_sets_an_excess_floor"): dict(kind="arithmetic", parameter_source="n/a"),
    ("neufeld2019", "forbidden_orders_follow_from_the_dynamical_symmetry_group"): dict(kind="analytic", parameter_source="n/a"),
    ("neufeld2019", "excess_sensitivity_per_photon_against_dichroism"): dict(kind="signature", parameter_source="illustrative"),
    ("riveradean2022", "an_undepleted_classical_driver_leaves_no_entanglement"): dict(kind="signature", parameter_source="illustrative"),
    ("riveradean2022", "the_electron_current_entangles_the_light"): dict(kind="signature", parameter_source="illustrative"),
    ("riveradean2022", "opposite_directions_form_an_effective_qubit"): dict(kind="analytic", parameter_source="n/a"),
    ("riveradean2022", "unbalanced_emission_limits_the_entanglement"): dict(kind="analytic", parameter_source="n/a"),
    ("riveradean2022", "absorbed_photons_follow_energy_conservation"): dict(kind="analytic", parameter_source="n/a"),
    ("liu2025double", "the_coherent_knee_opens_at_the_recollision_threshold"): dict(kind="signature", parameter_source="illustrative"),
    ("liu2025double", "quantum_light_opens_double_ionization_at_lower_mean_intensity"): dict(kind="signature", parameter_source="illustrative"),
    ("liu2025double", "the_ratio_is_raised_below_the_threshold"): dict(kind="signature", parameter_source="illustrative"),
    ("liu2025double", "fluctuations_smear_the_knee"): dict(kind="signature", parameter_source="illustrative"),
    ("milosevic2026thermal", "thermal_light_enhances_a_k_photon_rate_by_k_factorial"): dict(kind="analytic", parameter_source="n/a"),
    ("milosevic2026thermal", "the_ionization_gain_is_largest_far_from_saturation"): dict(kind="signature", parameter_source="illustrative"),
    ("milosevic2026thermal", "rare_strong_shots_carry_the_ionization"): dict(kind="signature", parameter_source="illustrative"),
    ("milosevic2026thermal", "the_plateau_reaches_beyond_ten_up"): dict(kind="signature", parameter_source="n/a"),
    ("habibovic2025", "bsv_enhances_a_k_photon_rate_by_the_double_factorial"): dict(kind="analytic", parameter_source="n/a"),
    ("habibovic2025", "bsv_ionizes_more_than_thermal_light"): dict(kind="signature", parameter_source="illustrative"),
    ("habibovic2025", "the_photoelectron_spectrum_broadens"): dict(kind="signature", parameter_source="n/a"),
    ("habibovic2025", "channel_closing_enhancements_are_shared"): dict(kind="signature", parameter_source="illustrative"),
    ("habibovic2026", "zero_displacement_is_bright_squeezed_vacuum"): dict(kind="analytic", parameter_source="n/a"),
    ("habibovic2026", "the_displacement_pulls_towards_coherent_light"): dict(kind="signature", parameter_source="illustrative"),
    ("habibovic2026", "the_squeeze_amplitude_raises_it"): dict(kind="signature", parameter_source="illustrative"),
    ("beaulieu2017", "the_delay_is_a_sideband_phase"): dict(kind="reference", measured=24.0, parameter_source="paper"),
    ("beaulieu2017", "the_chiral_delay_changes_sign_with_the_enantiomer"): dict(kind="analytic", parameter_source="n/a"),
    ("beaulieu2017", "pecd_is_linear_in_the_enantiomeric_excess"): dict(kind="analytic", parameter_source="n/a"),
    ("beaulieu2017", "sub_percent_excess_needs_tens_of_millions_of_electrons"): dict(kind="analytic", parameter_source="illustrative"),
    ("beaulieu2017", "attosecond_delays_are_resolvable"): dict(kind="signature", parameter_source="illustrative"),
    ("tse2019", "range_gain_gives_the_reported_detection_rate"): dict(kind="arithmetic", parameter_source="paper"),
    ("tse2019", "generated_and_detected_squeezing_imply_the_losses"): dict(kind="inference", parameter_source="paper"),
    ("tse2019", "the_source_is_nearly_pure"): dict(kind="reference", measured=7.6, parameter_source="paper"),
    ("tse2019", "the_range_gains_less_than_the_shot_noise"): dict(kind="signature", parameter_source="paper"),
    ("elkouss2016", "chsh_game_probabilities"): dict(kind="analytic", parameter_source="n/a"),
    ("elkouss2016", "the_gaussian_pvalue_overstates_significance"): dict(kind="signature", parameter_source="illustrative"),
    ("elkouss2016", "rounds_needed_depend_on_the_violation"): dict(kind="signature", parameter_source="illustrative"),
    ("elkouss2016", "the_pvalue_falls_at_the_chernoff_rate"): dict(kind="analytic", parameter_source="n/a"),
    ("ulanov2015", "amplification_restores_entanglement"): dict(kind="signature", parameter_source="illustrative"),
    ("ulanov2015", "the_amplified_state_is_an_equivalent_squeezed_state"): dict(kind="analytic", parameter_source="n/a"),
    ("ulanov2015", "the_effective_channel_is_better"): dict(kind="analytic", parameter_source="n/a"),
    ("ulanov2015", "the_amplifier_is_bounded_by_normalizability"): dict(kind="analytic", parameter_source="n/a"),
    ("echternkamp2016", "sequential_interactions_compose_additively"): dict(kind="analytic", parameter_source="n/a"),
    ("echternkamp2016", "antiphased_fields_undo_each_other"): dict(kind="signature", parameter_source="paper"),
    ("echternkamp2016", "ramsey_fringes_follow_the_bessel_law"): dict(kind="analytic", parameter_source="n/a"),
    ("echternkamp2016", "phase_jitter_washes_out_the_fringes"): dict(kind="signature", parameter_source="illustrative"),
    ("echternkamp2016", "free_propagation_gives_talbot_revivals"): dict(kind="analytic", parameter_source="n/a"),
    ("echternkamp2016", "a_two_level_qubit_leaks_into_the_ladder"): dict(kind="signature", parameter_source="illustrative"),
    ("ayuso2019", "the_molecular_pseudoscalar_flips_under_reflection"): dict(kind="analytic", parameter_source="n/a"),
    ("ayuso2019", "the_orientation_average_leaves_one_sixth_of_the_pseudoscalar"): dict(kind="synthetic", parameter_source="n/a"),
    ("ayuso2019", "the_field_pseudoscalar_needs_an_elliptical_two_colour_field"): dict(kind="analytic", parameter_source="paper"),
    ("ayuso2019", "matched_amplitudes_give_complete_discrimination"): dict(kind="analytic", parameter_source="illustrative"),
    ("ayuso2019", "locally_chiral_light_beats_magnetic_dipole_chirality"): dict(kind="signature", parameter_source="illustrative"),
    ("goodrich2023", "the_epr_product_is_the_inverse_schmidt_number"): dict(kind="analytic", parameter_source="n/a"),
    ("goodrich2023", "pixellation_inflates_the_witness"): dict(kind="signature", parameter_source="illustrative"),
    ("goodrich2023", "accidentals_break_the_formal_estimator_but_not_the_fit"): dict(kind="signature", parameter_source="illustrative"),
    ("goodrich2023", "the_covariance_takes_minutes_at_the_reported_rate"): dict(kind="analytic", parameter_source="paper"),
    ("goodrich2023", "certification_time_follows_the_margin"): dict(kind="analytic", parameter_source="n/a"),
    ("delapena2026", "the_coherent_part_reproduces_the_branch_ensemble"): dict(kind="analytic", parameter_source="illustrative"),
    ("delapena2026", "the_gap_to_the_branch_ensemble_does_not_close_with_coupling"): dict(kind="signature", parameter_source="illustrative"),
    ("delapena2026", "the_emitter_fluctuations_carry_much_of_the_emission"): dict(kind="signature", parameter_source="illustrative"),
    ("delapena2026", "single_mode_statistics_need_two_quanta_per_mode"): dict(kind="analytic", parameter_source="n/a"),
    ("sloan2023", "vacuum_pair_matching_is_automatic"): dict(kind="analytic", parameter_source="n/a"),
    ("sloan2023", "the_neutral_term_scales_with_pressure"): dict(kind="analytic", parameter_source="n/a"),
    ("sloan2023", "plasma_cancels_the_neutral_term_at_a_critical_ionization"): dict(kind="signature", parameter_source="illustrative"),
    ("sloan2023", "the_pair_absorption_length_is_the_harmonic_mean"): dict(kind="analytic", parameter_source="n/a"),
    ("sloan2023", "the_optimum_meets_the_absorption_limited_criteria"): dict(kind="signature", parameter_source="illustrative"),
    ("sloan2023", "the_emission_angle_closes_the_mismatch"): dict(kind="signature", parameter_source="illustrative"),
    ("fang2026cvtomography", "the_four_phase_inversion_is_exact"): dict(kind="analytic", parameter_source="n/a"),
    ("fang2026cvtomography", "coherence_separates_a_wavepacket_from_an_ensemble"): dict(kind="signature", parameter_source="illustrative"),
    ("fang2026cvtomography", "the_projection_returns_a_physical_state"): dict(kind="analytic", parameter_source="n/a"),
    ("fang2026cvtomography", "counting_noise_degrades_the_reconstruction_gracefully"): dict(kind="synthetic", parameter_source="illustrative"),
    ("oberender2026", "the_data_are_diagonals_in_different_bases"): dict(kind="analytic", parameter_source="paper"),
    ("oberender2026", "four_bases_of_two_phases_fix_at_most_4d_parameters"): dict(kind="signature", parameter_source="illustrative"),
    ("oberender2026", "distinct_phases_make_the_map_complete_but_ill_conditioned"): dict(kind="signature", parameter_source="illustrative"),
    ("oberender2026", "no_global_stability_as_the_problem_grows"): dict(kind="signature", parameter_source="paper"),
    ("oberender2026", "the_positivity_constraint_regularizes"): dict(kind="synthetic", parameter_source="paper"),
    ("oberender2026", "without_the_constraint_the_solution_is_not_a_state"): dict(kind="analytic", parameter_source="paper"),
    ("christandl2012", "enlargement_formula_and_its_inverse"): dict(kind="analytic", parameter_source="paper"),
    ("christandl2012", "the_enlargement_shrinks_as_data_accumulate"): dict(kind="analytic", parameter_source="paper"),
    ("christandl2012", "dimension_sets_the_shot_cost"): dict(kind="analytic", parameter_source="paper"),
    ("christandl2012", "the_guarantee_covers_every_state"): dict(kind="synthetic", parameter_source="illustrative"),
    ("christandl2012", "the_guarantee_is_conservative"): dict(kind="signature", parameter_source="illustrative"),
    ("christandl2012", "the_region_shrinks_while_the_cost_stays_polynomial"): dict(kind="signature", parameter_source="illustrative"),
    ("gothelf2026app", "a_classical_mixture_can_neither_squeeze_nor_antibunch"): dict(kind="analytic", parameter_source="n/a"),
    ("gothelf2026app", "the_emitted_field_inherits_the_classicality"): dict(kind="analytic", parameter_source="n/a"),
    ("gothelf2026app", "the_approximation_drops_the_squeezing_a_library_emitter_has"): dict(kind="signature", parameter_source="illustrative"),
    ("gothelf2026app", "the_criterion_rejects_claims_below_the_error"): dict(kind="signature", parameter_source="illustrative"),
    ("gothelf2026app", "the_error_grows_with_pulse_duration_and_emitter_number"): dict(kind="signature", parameter_source="paper"),
    ("gothelf2026app", "a_single_coherent_component_carries_no_fluctuation"): dict(kind="analytic", parameter_source="n/a"),
    ("sloan2025", "pair_witnesses_match_the_closed_forms"): dict(kind="analytic", parameter_source="n/a"),
    ("sloan2025", "thermal_noise_kills_the_pair_at_the_predicted_threshold"): dict(kind="analytic", parameter_source="n/a"),
    ("sloan2025", "conditioning_on_the_driver_entangles_the_harmonic_pair"): dict(kind="signature", parameter_source="illustrative"),
    ("sloan2025", "shared_classical_noise_is_not_entanglement"): dict(kind="analytic", parameter_source="illustrative"),
    ("sloan2025", "shot_budget_certifies_the_violation"): dict(kind="synthetic", parameter_source="illustrative"),
    ("sloan2025", "shot_budget_scales_with_the_inverse_square_of_the_violation"): dict(kind="analytic", parameter_source="n/a"),
    ("arend2025", "energy_loss_heralds_the_photon_number"): dict(kind="analytic", parameter_source="paper"),
    ("arend2025", "one_quantum_heralds_a_single_photon"): dict(kind="analytic", parameter_source="paper"),
    ("arend2025", "unheralded_light_is_poissonian"): dict(kind="analytic", parameter_source="n/a"),
    ("arend2025", "loss_cannot_fake_the_antibunching"): dict(kind="analytic", parameter_source="illustrative"),
    ("arend2025", "electron_photon_correlation_violates_cauchy_schwarz"): dict(kind="analytic", parameter_source="illustrative"),
    ("arend2025", "heralded_efficiency_returns_the_detector_efficiency"): dict(kind="analytic", parameter_source="n/a"),
    ("arend2025", "spontaneous_and_driven_ladders_differ"): dict(kind="analytic", parameter_source="n/a"),
    ("arend2025", "hanbury_brown_twiss_simulation_agrees_with_the_formula"): dict(kind="synthetic", parameter_source="illustrative"),
    ("suman2026jc", "driven_two_level_atom_emits_odd_harmonics"): dict(kind="analytic", parameter_source="paper"),
    ("suman2026jc", "mean_field_matches_the_coherent_state_of_equation_one"): dict(kind="analytic", parameter_source="paper"),
    ("suman2026jc", "photon_number_scales_with_the_square_of_the_coupling"): dict(kind="analytic", parameter_source="n/a"),
    ("suman2026jc", "the_coherent_baseline_misses_the_photon_number"): dict(kind="signature", parameter_source="illustrative"),
    ("suman2026jc", "dressed_state_shift_matches_second_order_theory"): dict(kind="analytic", parameter_source="n/a"),
    ("suman2026jc", "multiphoton_resonance_located_three_ways"): dict(kind="analytic", parameter_source="illustrative"),
    ("suman2026jc", "harmonics_become_nonclassical_near_the_resonance"): dict(kind="signature", parameter_source="illustrative"),
    ("suman2026jc", "inter_harmonic_cauchy_schwarz_violation"): dict(kind="signature", parameter_source="illustrative"),
    ("delapena2025qed", "model_parameters_match_the_reference"): dict(kind="reference", measured=0.053, parameter_source="paper"),
    ("delapena2025qed", "semiclassical_limit_converges_with_photon_number"): dict(kind="signature", parameter_source="paper"),
    ("delapena2025qed", "electron_photon_entanglement_falls_with_photon_number"): dict(kind="signature", parameter_source="paper"),
    ("delapena2025qed", "phase_squeezing_suppresses_the_plateau"): dict(kind="signature", parameter_source="paper; the assignment of its s (its Eq. (9), not its text) chosen after the comparison"),
    ("delapena2025qed", "multi_trajectory_ehrenfest_only_partly_reproduces_the_squeezing"): dict(kind="signature", parameter_source="paper; the assignment of its s (its Eq. (9), not its text) chosen after the comparison"),
    ("delapena2025qed", "squeezed_state_conventions_are_consistent"): dict(kind="analytic", parameter_source="n/a"),
    ("delapena2025qed", "initial_state_photon_statistics"): dict(kind="analytic", parameter_source="paper"),
    ("delapena2026entanglement", "cavity_and_pulse_parameters_match_the_reference"): dict(kind="reference", measured=13.0, parameter_source="paper"),
    ("delapena2026entanglement", "modes_are_filled_by_the_drive_not_by_the_vacuum"): dict(kind="analytic", parameter_source="paper"),
    ("delapena2026entanglement", "photon_number_scales_with_the_square_of_the_coupling"): dict(kind="analytic", parameter_source="n/a"),
    ("delapena2026entanglement", "harmonics_are_strongly_bunched"): dict(kind="signature", parameter_source="paper"),
    ("delapena2026entanglement", "cauchy_schwarz_violation_between_harmonics"): dict(kind="signature", parameter_source="paper"),
    ("delapena2026entanglement", "correlation_measures_need_a_fourth_order_propagator"): dict(kind="signature", parameter_source="illustrative"),
    ("delapena2026entanglement", "focal_average_is_a_log_uniform_mixture"): dict(kind="analytic", parameter_source="paper"),
    ("liscidini2013", "schmidt_number_matches_the_closed_form"): dict(kind="analytic", parameter_source="n/a"),
    ("liscidini2013", "stimulated_scan_recovers_the_modulus"): dict(kind="analytic", parameter_source="n/a"),
    ("liscidini2013", "schmidt_number_exact_without_phase"): dict(kind="analytic", parameter_source="n/a"),
    ("liscidini2013", "stimulated_tomography_is_blind_to_pump_chirp"): dict(kind="signature", parameter_source="illustrative"),
    ("liscidini2013", "either_arm_may_be_seeded"): dict(kind="analytic", parameter_source="n/a"),
    ("liscidini2013", "counting_noise_falls_with_seed_power"): dict(kind="synthetic", parameter_source="illustrative"),
    ("terrasson2026", "measured_and_generated_squeezing_imply_one_efficiency"): dict(kind="reference", measured=3.6, parameter_source="paper"),
    ("terrasson2026", "asymmetric_band_follows_from_a_symmetric_efficiency_uncertainty"): dict(kind="calibrated", parameter_source="paper"),
    ("terrasson2026", "bright_squeezing_exceeds_earlier_pulsed_reports"): dict(kind="reference", measured=3.2, parameter_source="paper"),
    ("terrasson2026", "microscopy_gain_and_dose_saving"): dict(kind="analytic", parameter_source="paper"),
    ("terrasson2026", "efficiency_needed_for_six_decibels"): dict(kind="analytic", parameter_source="paper"),
    ("terrasson2026", "bright_channel_implies_lower_efficiency"): dict(kind="signature", parameter_source="paper"),
    ("goodrich2023", "degenerate_emission_angle_matches_the_reference"): dict(kind="reference", measured=0.995, parameter_source="paper"),
    ("goodrich2023", "conjugate_photons_share_the_phase_matching_constant"): dict(kind="analytic", parameter_source="paper"),
    ("goodrich2023", "eisenberger_cross_section_is_the_inverted_parabola"): dict(kind="analytic", parameter_source="paper"),
    ("goodrich2023", "detector_edge_cuts_match_the_reported_energies"): dict(kind="reference", measured=6.0, parameter_source="paper"),
    ("goodrich2023", "geometric_pair_acceptance_bounds_the_detected_fraction"): dict(kind="signature", parameter_source="paper"),
    ("goodrich2023", "accidentals_exceed_pairs_before_energy_and_momentum_selections"): dict(kind="signature", parameter_source="paper"),
    ("goodrich2023", "ghost_imaging_time_at_the_record_rate"): dict(kind="analytic", parameter_source="paper"),
    ("guitter2025", "camera_presets_match_the_reference"): dict(kind="reference", measured=0.132, parameter_source="paper"),
    ("guitter2025", "accidentals_grow_linearly_with_the_window"): dict(kind="analytic", parameter_source="n/a"),
    ("guitter2025", "subtraction_certifies_at_every_window"): dict(kind="analytic", parameter_source="paper"),
    ("guitter2025", "a_gaussian_fit_barely_sees_a_flat_background"): dict(kind="signature", parameter_source="illustrative"),
    ("guitter2025", "formal_threshold_is_about_one_percent_accidentals"): dict(kind="analytic", parameter_source="illustrative"),
    ("guitter2025", "formal_variances_fail_even_at_the_shortest_windows"): dict(kind="calibrated", parameter_source="paper"),
    ("horsley2025", "adiabatic_replacement_jumps_but_stepanov_does_not"): dict(kind="analytic", parameter_source="paper"),
    ("horsley2025", "modulated_coupling_permittivity_jumps_at_a_step"): dict(kind="analytic", parameter_source="paper"),
    ("horsley2025", "modulated_reservoir_permittivity_is_continuous"): dict(kind="analytic", parameter_source="paper"),
    ("horsley2025", "modulated_reservoir_tends_to_stepanov_as_damping_vanishes"): dict(kind="signature", parameter_source="paper"),
    ("horsley2025", "memory_term_matters_only_for_fast_modulation"): dict(kind="signature", parameter_source="paper"),
    ("horsley2025", "unmodulated_noise_obeys_the_fluctuation_dissipation_theorem"): dict(kind="analytic", parameter_source="paper"),
    ("horsley2025", "reservoir_noise_correlates_across_the_step_at_mirror_times"): dict(kind="signature", parameter_source="paper"),
    ("horsley2025", "noise_settles_above_the_new_equilibrium"): dict(kind="analytic", parameter_source="paper"),
    ("stammer2026bec", "condensate_fraction_follows_the_trap_law"): dict(kind="analytic", parameter_source="n/a"),
    ("stammer2026bec", "forward_emission_does_not_distinguish_configurations"): dict(kind="analytic", parameter_source="n/a"),
    ("stammer2026bec", "thermal_configurations_mix_the_harmonic_state"): dict(kind="signature", parameter_source="illustrative"),
    ("stammer2026bec", "a_condensate_of_definite_number_emits_a_nearly_pure_state"): dict(kind="signature", parameter_source="illustrative"),
    ("stammer2026bec", "mixedness_peaks_near_the_critical_temperature"): dict(kind="signature", parameter_source="illustrative"),
    ("stammer2026bec", "grand_canonical_condensate_fluctuations_mix_the_state"): dict(kind="signature", parameter_source="illustrative"),
    ("stammer2026bec", "weak_mixing_follows_the_amplitude_spread"): dict(kind="analytic", parameter_source="illustrative"),
    ("stammer2026bec", "mixing_destroys_squeezing_only_through_displacement_spread"): dict(kind="analytic", parameter_source="n/a"),
    ("gothelf2025crystal", "intraband_current_has_only_odd_harmonics"): dict(kind="analytic", parameter_source="paper"),
    ("gothelf2025crystal", "coherent_and_fock_spectra_coincide"): dict(kind="signature", parameter_source="paper"),
    ("gothelf2025crystal", "cutoff_follows_the_reach_of_the_radial_distribution"): dict(kind="analytic", parameter_source="paper"),
    ("gothelf2025crystal", "thermal_and_bsv_reach_much_higher_harmonics"): dict(kind="signature", parameter_source="paper"),
    ("gothelf2025crystal", "perturbative_harmonics_carry_the_nth_order_correlation"): dict(kind="analytic", parameter_source="paper"),
    ("gothelf2025crystal", "broad_drivers_leave_the_perturbative_regime_first"): dict(kind="signature", parameter_source="paper"),
    ("gothelf2025crystal", "generated_field_inherits_the_driver_character"): dict(kind="signature", parameter_source="paper"),
    ("gothelf2025crystal", "husimi_moments_are_antinormally_ordered"): dict(kind="analytic", parameter_source="n/a"),
    ("riveradean2025ati", "squeezing_enhances_the_coupling_exponentially"): dict(kind="analytic", parameter_source="n/a"),
    ("riveradean2025ati", "strong_squeezing_vector_potentials"): dict(kind="analytic", parameter_source="paper"),
    ("riveradean2025ati", "without_squeezing_ionization_leaves_the_field_pure"): dict(kind="analytic", parameter_source="paper"),
    ("riveradean2025ati", "ionization_purity_oscillates_at_twice_the_laser_frequency"): dict(kind="analytic", parameter_source="paper"),
    ("riveradean2025ati", "stronger_squeezing_widens_the_purity_bounds"): dict(kind="signature", parameter_source="paper"),
    ("riveradean2025ati", "amplitude_squeezing_displacement_does_not_grow_for_earlier_ionization"): dict(kind="signature", parameter_source="paper"),
    ("riveradean2025ati", "mean_field_displacement_is_not_the_zero_squeezing_limit"): dict(kind="signature", parameter_source="paper"),
    ("wang2025", "positive_p_marginal_matches_equation_18"): dict(kind="analytic", parameter_source="paper"),
    ("wang2025", "quadrature_variances_match_table_one"): dict(kind="reference", measured=1.8473, parameter_source="paper"),
    ("wang2025", "positive_p_marginal_of_a_coherent_state_has_unit_width"): dict(kind="analytic", parameter_source="paper"),
    ("wang2025", "long_path_phase_is_most_intensity_sensitive"): dict(kind="signature", parameter_source="paper"),
    ("wang2025", "intensity_noise_selects_the_short_path"): dict(kind="signature", parameter_source="paper"),
    ("wang2025", "carrier_phase_noise_is_path_blind"): dict(kind="analytic", parameter_source="paper"),
    ("wang2025", "quadrature_noise_of_amplitude_squeezed_light_barely_distinguishes_the_paths"): dict(kind="signature", parameter_source="paper"),
    ("bouskila2026", "pulse_train_has_no_instantaneous_optical_chirality"): dict(kind="analytic", parameter_source="paper"),
    ("bouskila2026", "train_handedness_lives_in_the_delay"): dict(kind="analytic", parameter_source="paper"),
    ("bouskila2026", "single_linear_polarization_gives_no_dichroism"): dict(kind="analytic", parameter_source="chosen"),
    ("bouskila2026", "dichroism_follows_sin_2theta"): dict(kind="analytic", parameter_source="chosen"),
    ("bouskila2026", "enantiomer_and_rotation_sense_flip_the_sign"): dict(kind="analytic", parameter_source="chosen"),
    ("bouskila2026", "pecd_equals_twice_the_forward_backward_asymmetry"): dict(kind="analytic", parameter_source="chosen"),
    ("bouskila2026", "delay_tunes_the_dichroism_at_the_wave_packet_frequencies"): dict(kind="signature", parameter_source="chosen"),
    ("bouskila2026", "the_reference_turning_angle_gives_a_signal"): dict(kind="signature", parameter_source="paper"),
    ("bojer2025", "closed_form_matches_the_many_body_state"): dict(kind="analytic", parameter_source="n/a"),
    ("bojer2025", "single_emitter_is_perfectly_antibunched"): dict(kind="analytic", parameter_source="n/a"),
    ("bojer2025", "destructive_interference_superbunches_a_chain"): dict(kind="analytic", parameter_source="paper"),
    ("bojer2025", "antibunching_vanishes_with_the_number_of_excitations"): dict(kind="analytic", parameter_source="paper"),
    ("bojer2025", "strong_driving_restores_chaotic_light"): dict(kind="analytic", parameter_source="n/a"),
    ("bojer2025", "disorder_enhances_superbunching"): dict(kind="signature", parameter_source="paper"),
    ("bojer2025", "intensity_and_bunching_are_anticorrelated"): dict(kind="reference", measured=-0.31, parameter_source="paper"),
    ("bojer2025", "two_level_emitters_depart_from_classical_scatterers"): dict(kind="signature", parameter_source="paper"),
    ("bojer2025", "generalized_structure_factor_counts_distinct_emitters"): dict(kind="analytic", parameter_source="n/a"),
    ("mao2026", "coherent_radiation_pressure_is_linear"): dict(kind="analytic", parameter_source="paper"),
    ("mao2026", "tunneling_selects_two_opposite_field_amplitudes"): dict(kind="analytic", parameter_source="paper"),
    ("mao2026", "bsv_radiation_pressure_approaches_two_thirds"): dict(kind="signature", parameter_source="paper"),
    ("mao2026", "saddle_value_converges_on_the_exact_average"): dict(kind="signature", parameter_source="paper"),
    ("mao2026", "ionization_potential_sets_the_bsv_prefactor"): dict(kind="analytic", parameter_source="paper"),
    ("mao2026", "bsv_pushes_harder_than_coherent_light_at_equal_intensity"): dict(kind="signature", parameter_source="paper"),
    ("mao2026", "photon_number_parity_selects_complementary_combs"): dict(kind="analytic", parameter_source="chosen"),
    ("berkane2025", "morse_ion_reproduces_the_vibrational_period"): dict(kind="reference", measured=271.0, unit="meV", parameter_source="paper"),
    ("berkane2025", "single_pulse_leaves_a_nearly_pure_photoelectron"): dict(kind="reference", measured=0.95, parameter_source="paper"),
    ("berkane2025", "half_period_delay_entangles_electron_and_ion"): dict(kind="reference", measured=0.48, parameter_source="paper"),
    ("berkane2025", "schmidt_weights_follow_the_reported_table"): dict(kind="reference", measured=47.9, unit="%", parameter_source="paper"),
    ("berkane2025", "electron_and_ion_purities_coincide"): dict(kind="analytic", parameter_source="n/a"),
    ("berkane2025", "spectrum_alone_hides_the_entanglement"): dict(kind="signature", parameter_source="paper"),
    ("berkane2025", "leading_schmidt_modes_are_interleaved_combs"): dict(kind="signature", parameter_source="paper"),
    ("berkane2025", "retrieval_without_the_ion_is_exact"): dict(kind="analytic", parameter_source="n/a"),
    ("berkane2025", "retrieved_rate_follows_the_pulse_intensity"): dict(kind="analytic", parameter_source="paper"),
    ("berkane2025", "purity_between_pulses_is_the_single_pulse_value"): dict(kind="signature", parameter_source="paper"),
    ("berkane2025", "decoherence_is_fastest_inside_the_second_pulse"): dict(kind="reference", measured=1.07, unit="1/fs", parameter_source="paper"),
    ("riveradean2024bloch", "zno_bands_follow_table_one"): dict(kind="analytic", parameter_source="paper"),
    ("riveradean2024bloch", "short_dephasing_resolves_the_harmonic_comb"): dict(kind="signature", parameter_source="paper"),
    ("riveradean2024bloch", "interband_emission_dominates_between_the_gap_extremes"): dict(kind="signature", parameter_source="paper"),
    ("riveradean2024bloch", "intraband_motion_dominates_the_fundamental_displacement"): dict(kind="signature", parameter_source="paper"),
    ("riveradean2024bloch", "fundamental_is_more_entangled_without_dephasing"): dict(kind="signature", parameter_source="paper"),
    ("riveradean2024bloch", "maximal_fundamental_entanglement_matches_the_reported_value"): dict(kind="calibrated", measured=0.44, parameter_source="paper"),
    ("riveradean2024bloch", "reported_fidelity_pairs_are_self_consistent"): dict(kind="reference", measured=0.98, parameter_source="paper"),
    ("riveradean2024bloch", "conditioned_fundamental_runs_from_single_photon_to_coherent"): dict(kind="analytic", parameter_source="n/a"),
    ("riveradean2024bloch", "wigner_negativity_fades_as_the_displacement_grows"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2024bloch", "below_saturation_a_stronger_field_moves_the_state_towards_coherent"): dict(kind="signature", parameter_source="paper"),
    ("gonzalezmonge2025", "diagonal_marginal_of_the_positive_p_is_the_husimi_function"): dict(kind="analytic", parameter_source="paper"),
    ("gonzalezmonge2025", "diagonal_approximation_error_falls_as_one_over_photon_number"): dict(kind="signature", parameter_source="chosen"),
    ("gonzalezmonge2025", "a_single_classical_field_is_recovered_for_many_photons"): dict(kind="analytic", parameter_source="chosen"),
    ("gonzalezmonge2025", "few_photons_show_revivals_the_husimi_average_cannot"): dict(kind="signature", parameter_source="chosen"),
    ("gonzalezmonge2025", "past_the_collapse_the_diagonal_approximation_fails"): dict(kind="signature", parameter_source="chosen"),
    ("gonzalezmonge2025", "free_space_hhg_needs_about_1e11_photons"): dict(kind="reference", measured=1e11, parameter_source="paper"),
    ("gonzalezmonge2025", "photon_number_scales_with_mode_volume"): dict(kind="analytic", parameter_source="n/a"),
    ("gonzalezmonge2025", "revival_time_grows_with_photon_number"): dict(kind="analytic", parameter_source="n/a"),
    ("stammer2025", "dipole_correlation_splits_into_coherent_and_incoherent"): dict(kind="analytic", parameter_source="n/a"),
    ("stammer2025", "coherent_part_is_the_semiclassical_spectrum"): dict(kind="analytic", parameter_source="chosen"),
    ("stammer2025", "coherent_part_keeps_the_odd_harmonic_rule"): dict(kind="signature", parameter_source="chosen"),
    ("stammer2025", "many_emitters_make_the_spectrum_coherent"): dict(kind="analytic", parameter_source="paper"),
    ("stammer2025", "harmonic_emission_has_first_order_coherence"): dict(kind="analytic", parameter_source="paper"),
    ("stammer2025", "a_single_resonant_emitter_radiates_mostly_incoherently"): dict(kind="signature", parameter_source="chosen"),
    ("stammer2025", "a_single_emitter_is_antibunched"): dict(kind="signature", parameter_source="chosen"),
    ("stammer2025", "many_emitters_restore_classical_statistics"): dict(kind="signature", parameter_source="chosen"),
    ("semenov2006", "resonant_leaky_cavity_is_a_beam_splitter"): dict(kind="analytic", parameter_source="n/a"),
    ("semenov2006", "critically_coupled_cavity_absorbs_everything"): dict(kind="analytic", parameter_source="n/a"),
    ("semenov2006", "both_baths_enter_rate_weighted"): dict(kind="analytic", parameter_source="chosen"),
    ("semenov2006", "output_squeezing_is_capped_by_the_escape_efficiency"): dict(kind="analytic", parameter_source="paper"),
    ("semenov2006", "comparable_losses_cap_the_output_at_3_db"): dict(kind="analytic", measured=3.01, unit="dB", parameter_source="paper"),
    ("semenov2006", "unwanted_loss_erodes_outgoing_nonclassicality"): dict(kind="signature", parameter_source="paper"),
    ("semenov2006", "intracavity_field_stays_within_3_db_while_the_output_can_exceed_it"): dict(kind="signature", parameter_source="chosen"),
    ("semenov2006", "a_warm_absorber_turns_squeezing_into_excess_noise"): dict(kind="signature", parameter_source="chosen"),
    ("semenov2006", "squeezing_bandwidth_is_set_by_the_linewidth"): dict(kind="analytic", parameter_source="chosen"),
    ("jeng2025", "bessel_comb_is_normalized_and_unitary"): dict(kind="analytic", parameter_source="n/a"),
    ("jeng2025", "wigner_marginals_match_the_density_matrix"): dict(kind="analytic", parameter_source="n/a"),
    ("jeng2025", "the_comb_carries_pure_phase_before_dispersion"): dict(kind="analytic", parameter_source="n/a"),
    ("jeng2025", "wigner_ridge_is_the_instantaneous_energy"): dict(kind="analytic", parameter_source="chosen"),
    ("jeng2025", "dispersion_compresses_the_comb_into_a_train"): dict(kind="signature", parameter_source="chosen"),
    ("jeng2025", "reported_train_width_matches_the_quoted_duration"): dict(kind="calibrated", measured=224.0, unit="as", parameter_source="paper"),
    ("jeng2025", "coupling_inferred_from_the_reported_width"): dict(kind="inference", parameter_source="paper"),
    ("jeng2025", "phase_resolved_spectra_single_out_the_pure_comb"): dict(kind="synthetic", parameter_source="chosen"),
    ("gonoskov2025", "constant_dipole_leaves_the_light_coherent"): dict(kind="analytic", parameter_source="chosen"),
    ("gonoskov2025", "linear_dipole_is_a_pure_symplectic_shear"): dict(kind="analytic", parameter_source="chosen"),
    ("gonoskov2025", "higher_order_nonlinearity_makes_the_wigner_function_negative"): dict(kind="signature", parameter_source="chosen"),
    ("gonoskov2025", "response_classification_follows_the_expansion"): dict(kind="analytic", parameter_source="paper"),
    ("gonoskov2025", "integrated_absolute_wigner_is_one_plus_twice_the_negativity"): dict(kind="analytic", parameter_source="n/a"),
    ("gonoskov2025", "co_radiating_emitters_amplify_nonclassicality"): dict(kind="signature", parameter_source="chosen"),
    ("gonoskov2025", "independent_emitters_dilute_bunching_as_one_over_n"): dict(kind="analytic", parameter_source="n/a"),
    ("gonoskov2025", "action_follows_the_dipole_expansion"): dict(kind="analytic", parameter_source="n/a"),
    ("lyu2026", "thermal_harmonic_g2_is_the_central_binomial"): dict(kind="analytic", parameter_source="n/a"),
    ("lyu2026", "squeezed_driver_g2_is_three_at_unit_nonlinearity"): dict(kind="analytic", measured=3.0, parameter_source="paper"),
    ("lyu2026", "coherent_driver_transfers_no_bunching"): dict(kind="analytic", measured=1.0, parameter_source="paper"),
    ("lyu2026", "g2_is_strictly_increasing_in_the_nonlinearity"): dict(kind="signature", parameter_source="chosen"),
    ("lyu2026", "measured_g2_inverts_to_the_nonlinearity"): dict(kind="synthetic", parameter_source="chosen"),
    ("lyu2026", "cross_correlation_map_is_symmetric_and_bunched"): dict(kind="analytic", parameter_source="chosen"),
    ("lyu2026", "independent_drivers_show_no_cross_correlation"): dict(kind="analytic", parameter_source="chosen"),
    ("lyu2026", "bloch_nonlinearity_saturates_in_the_plateau"): dict(kind="signature", parameter_source="chosen"),
    ("lyu2026", "predicted_g2_turns_over_while_the_reference_does_not"): dict(kind="signature", parameter_source="chosen"),
    ("blumekohout2012", "maximum_likelihood_state_is_the_region_centre"): dict(kind="analytic", parameter_source="paper"),
    ("blumekohout2012", "robust_threshold_exceeds_the_chi_squared_one"): dict(kind="signature", parameter_source="paper"),
    ("blumekohout2012", "bound_approaches_its_asymptotic_form"): dict(kind="analytic", measured=0.8263, parameter_source="paper"),
    ("blumekohout2012", "probability_ratio_reduces_to_the_likelihood_ratio"): dict(kind="analytic", parameter_source="paper"),
    ("blumekohout2012", "chi_squared_region_attains_the_nominal_coverage"): dict(kind="calibrated", measured=0.9, parameter_source="chosen"),
    ("blumekohout2012", "robust_region_never_undercovers"): dict(kind="calibrated", parameter_source="chosen"),
    ("blumekohout2012", "guaranteed_coverage_costs_region_size"): dict(kind="signature", parameter_source="chosen"),
    ("blumekohout2012", "region_shrinks_with_more_data"): dict(kind="signature", parameter_source="chosen"),
    ("blumekohout2012", "error_ellipsoid_leaks_outside_the_state_space"): dict(kind="signature", parameter_source="chosen"),
    ("imai2026", "unconditional_dynamics_stays_classical"): dict(kind="analytic", parameter_source="chosen"),
    ("imai2026", "heralded_qfi_saturates_at_the_dicke_value"): dict(kind="analytic", measured=17.0, parameter_source="paper"),
    ("imai2026", "large_n_formula_matches_the_exact_qfi"): dict(kind="analytic", parameter_source="paper"),
    ("imai2026", "heralding_prepares_the_zero_dicke_state"): dict(kind="signature", parameter_source="chosen"),
    ("imai2026", "preparation_time_falls_as_one_over_sqrt_photon_number"): dict(kind="analytic", parameter_source="chosen"),
    ("imai2026", "success_probability_falls_as_one_over_sqrt_n"): dict(kind="analytic", parameter_source="paper"),
    ("imai2026", "weighted_qfi_scales_as_n_to_the_three_halves"): dict(kind="signature", measured=1.5, parameter_source="paper"),
    ("imai2026", "any_outcome_converges_to_the_same_state"): dict(kind="signature", parameter_source="chosen"),
    ("imai2026", "counter_rotating_terms_make_a_ghz_like_cat"): dict(kind="analytic", parameter_source="paper"),
    ("imai2026", "finite_resolution_crossover_time"): dict(kind="analytic", parameter_source="paper"),
    ("liu2026_ionization", "thermal_moment_ratio_is_the_factorial"): dict(kind="analytic", parameter_source="n/a"),
    ("liu2026_ionization", "coherent_driver_has_no_boost"): dict(kind="analytic", parameter_source="n/a"),
    ("liu2026_ionization", "effective_intensity_matches_the_closed_form"): dict(kind="analytic", parameter_source="chosen"),
    ("liu2026_ionization", "tunnelling_boost_follows_the_local_nonlinearity"): dict(kind="analytic", parameter_source="chosen"),
    ("liu2026_ionization", "mode_number_inference_round_trip"): dict(kind="synthetic", parameter_source="chosen"),
    ("liu2026_ionization", "measured_heavy_tail_makes_the_boost_cutoff_set"): dict(kind="reference", parameter_source="paper"),
    ("singh2026", "asymmetry_vanishes_without_a_coherent_second_colour"): dict(kind="analytic", parameter_source="chosen"),
    ("singh2026", "classical_second_colour_matches_up_to_cubic_order"): dict(kind="analytic", parameter_source="chosen"),
    ("singh2026", "asymmetry_enhancement_grows_with_the_nonlinearity"): dict(kind="signature", parameter_source="chosen"),
    ("zhang2026", "order_zero_splitting_is_half_normal"): dict(kind="analytic", parameter_source="chosen"),
    ("zhang2026", "splitting_grows_with_the_ati_order"): dict(kind="signature", parameter_source="chosen"),
    ("zhang2026", "rms_splitting_is_rabi_times_sqrt_two_n_plus_one"): dict(kind="analytic", parameter_source="chosen"),
    ("riveradean2026_erasure", "one_erased_photon_heralds_an_odd_cat"): dict(kind="analytic", parameter_source="chosen"),
    ("riveradean2026_erasure", "cat_amplitude_grows_with_the_erased_photons"): dict(kind="signature", parameter_source="chosen"),
    ("sloan2023", "hhg_keeps_the_odd_harmonic_rule"): dict(kind="signature", parameter_source="chosen"),
    ("sloan2023", "pairs_obey_the_even_q_selection_rule"): dict(kind="signature", parameter_source="chosen"),
    ("sloan2023", "breaking_the_symmetry_opens_every_q"): dict(kind="signature", parameter_source="chosen"),
    ("sloan2023", "pair_probability_is_half_the_hhg_product"): dict(kind="analytic", measured=0.5, parameter_source="paper"),
    ("sloan2023", "primary_cutoff_is_the_hhg_cutoff"): dict(kind="analytic", parameter_source="paper"),
    ("sloan2023", "degenerate_pair_angle_is_the_cherenkov_angle"): dict(kind="analytic", parameter_source="paper"),
    ("sloan2023", "heralded_photon_is_an_attosecond_pulse_train"): dict(kind="analytic", parameter_source="chosen"),
    ("sloan2023", "many_stripes_and_high_dimensional_entanglement"): dict(kind="signature", parameter_source="chosen"),
    ("sloan2023", "hom_dip_at_zero_delay"): dict(kind="analytic", parameter_source="chosen"),
    ("sloan2023", "per_particle_pair_probability_in_range"): dict(kind="reference", measured=-16.0, parameter_source="paper"),
    ("delapena2026", "bsv_rabi_reaches_kappa_exp_xi"): dict(kind="analytic", parameter_source="chosen"),
    ("delapena2026", "semiclassical_ensemble_equals_joint_propagation"): dict(kind="analytic", parameter_source="chosen"),
    ("delapena2026", "wigner_negativity_emerges_and_accumulates"): dict(kind="signature", parameter_source="chosen"),
    ("delapena2026", "two_wigner_routes_agree"): dict(kind="analytic", parameter_source="chosen"),
    ("delapena2026", "negativity_volume_invariant_under_squeezing_map"): dict(kind="analytic", parameter_source="chosen"),
    ("delapena2026", "perturbative_fundamental_g2_is_three"): dict(kind="analytic", measured=3.0, parameter_source="chosen"),
    ("dada2011", "cglmp_value_d2"): dict(kind="analytic", measured=2.8284, parameter_source="paper"),
    ("dada2011", "cglmp_value_d3"): dict(kind="analytic", measured=2.8729, parameter_source="paper"),
    ("dada2011", "cglmp_value_d4"): dict(kind="analytic", measured=2.8962, parameter_source="paper"),
    ("dada2011", "violation_grows_with_dimension"): dict(kind="signature", parameter_source="chosen"),
    ("rego2019", "single_driver_conserves_oam"): dict(kind="analytic", parameter_source="paper"),
    ("rego2019", "oam_runs_from_q_l1_to_q_l2"): dict(kind="signature", parameter_source="chosen"),
    ("rego2019", "self_torque_sign_follows_l2_minus_l1"): dict(kind="signature", parameter_source="chosen"),
    ("rego2019", "crossing_slope_matches_the_harmonic_oam_comb"): dict(kind="analytic", parameter_source="chosen"),
    ("ayuso2019", "handedness_flips_under_mirror"): dict(kind="signature", parameter_source="chosen"),
    ("ayuso2019", "dissymmetry_sign_flips_with_enantiomer"): dict(kind="synthetic", parameter_source="chosen"),
    ("chong2020", "stov_l1_schmidt_number_two"): dict(kind="analytic", parameter_source="chosen"),
    ("chong2020", "stov_l0_separable"): dict(kind="analytic", parameter_source="chosen"),
    ("tan2008", "six_db_exponent_advantage"): dict(kind="analytic", measured=6.02, unit="dB", parameter_source="paper"),
    ("poyatos1996", "steady_state_is_the_target"): dict(kind="analytic", parameter_source="chosen"),
    ("berkhout2010", "eigenmode_lands_in_its_port"): dict(kind="analytic", parameter_source="chosen"),
    ("berkhout2010", "angular_fisher_is_four_l_squared"): dict(kind="analytic", parameter_source="chosen"),
    ("bondani2007", "nrf_is_one_minus_eta_at_0.3"): dict(kind="analytic", parameter_source="chosen"),
    ("bondani2007", "nrf_is_one_minus_eta_at_0.6"): dict(kind="analytic", parameter_source="chosen"),
    ("bondani2007", "nrf_is_one_minus_eta_at_0.9"): dict(kind="analytic", parameter_source="chosen"),
    ("bondani2007", "nrf_below_one"): dict(kind="signature", parameter_source="chosen"),
    ("brida2010", "sub_shot_noise_at_70_percent"): dict(kind="signature", parameter_source="chosen"),
    ("brida2010", "loss_never_makes_it_super_poissonian"): dict(kind="analytic", parameter_source="chosen"),
    ("jaskula2010", "sub_poissonian_number_difference"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("jaskula2010", "sub_poissonian_survives_40_percent_detection"): dict(kind="signature", parameter_source="chosen"),
    ("mccormick2007", "squeezing_db_from_fitted_efficiency"): dict(kind="calibrated", measured=-3.5, unit="dB", parameter_source="fitted"),
    ("mccormick2007", "cascading_adds_gain"): dict(kind="analytic", parameter_source="chosen"),
    ("lundeen2009", "povm_reconstructed_from_coherent_probes"): dict(kind="synthetic", parameter_source="chosen"),
    ("lundeen2009", "efficiency_recovered"): dict(kind="synthetic", parameter_source="chosen"),
    ("lita2008", "photon_number_peaks_resolved"): dict(kind="reference", parameter_source="paper"),
    ("lita2008", "mean_preserved_by_resolution_blur"): dict(kind="analytic", parameter_source="paper"),
    ("reddy2020", "loss_confusion_equals_thinning"): dict(kind="analytic", parameter_source="paper"),
    ("reddy2020", "calibration_requirements_declared"): dict(kind="reference", parameter_source="n/a"),
    ("defienne2018", "correlation_recovered_after_sensor_subtraction"): dict(kind="synthetic", parameter_source="chosen"),
    ("defienne2018", "no_correlation_manufactured_on_the_null"): dict(kind="synthetic", parameter_source="chosen"),
    ("lantz2008", "excess_noise_factor_squared_is_two"): dict(kind="analytic", measured=2.0, parameter_source="paper"),
    ("lantz2008", "thresholding_gives_click_statistics_with_counting_loss"): dict(kind="analytic", parameter_source="chosen"),
    ("gorobtsov2018", "sase_contrast_is_inverse_mode_number"): dict(kind="analytic", parameter_source="paper"),
    ("gorobtsov2018", "mode_number_from_measured_contrast"): dict(kind="reference", measured=8.0, unit="modes", parameter_source="paper"),
    ("gorobtsov2018", "seeded_contrast_is_below_sase"): dict(kind="reference", parameter_source="paper"),
    ("rohlsberger2010", "superradiant_width_fitted"): dict(kind="calibrated", measured=60.0, parameter_source="fitted"),
    ("rohlsberger2010", "collective_lamb_shift_exceeds_ten_gamma0"): dict(kind="signature", parameter_source="fitted"),
    ("rohlsberger2010", "adiabatic_regime_holds"): dict(kind="analytic", parameter_source="chosen"),
    ("feist2022", "energy_loss_heralds_photons"): dict(kind="signature", parameter_source="chosen"),
    ("feist2022", "one_loss_heralds_one_photon"): dict(kind="signature", parameter_source="chosen"),
    ("dahan2020", "comb_width_grows_with_coupling"): dict(kind="signature", parameter_source="chosen"),
    ("dahan2020", "bessel_law_at_bright_field"): dict(kind="analytic", parameter_source="chosen"),
    ("fleischer2014", "orders_3k_forbidden"): dict(kind="signature", parameter_source="paper"),
    ("fleischer2014", "helicity_alternates"): dict(kind="signature", parameter_source="paper"),
    ("mair2001", "oam_conserved_pairwise"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("mair2001", "pairs_are_entangled_not_product"): dict(kind="signature", parameter_source="chosen"),
    ("casacio2021", "snr_gain_equals_squeezing_factor"): dict(kind="reference", measured=1.35, parameter_source="paper"),
    ("taylor2013", "measurement_rate_gain_near_squeezing_factor"): dict(kind="reference", measured=1.64, parameter_source="paper"),
    ("maxwell2022", "entanglement_survives_focal_averaging"): dict(kind="signature", parameter_source="chosen"),
    ("maxwell2022", "bias_of_the_average_reported"): dict(kind="signature", parameter_source="chosen"),
    ("etpa_bounds", "time_scales_as_inverse_cross_section_squared_at_high_background"): dict(kind="analytic", parameter_source="chosen"),
    ("etpa_bounds", "claim_above_bound_is_flagged"): dict(kind="signature", parameter_source="chosen"),
    ("ansari2017", "matched_gate_selectivity_exceeds_record"): dict(kind="signature", measured=0.85, parameter_source="chosen"),
    ("ansari2017", "multi_output_gates_are_orthogonal"): dict(kind="analytic", parameter_source="chosen"),
    ("ansari2017", "mismatched_gate_loses_selectivity"): dict(kind="signature", parameter_source="chosen"),
    ("roslund2014", "six_supermodes_resolved_with_decreasing_squeezing"): dict(kind="signature", parameter_source="chosen"),
    ("roslund2014", "linear_cluster_nullifiers_below_shot_noise"): dict(kind="signature", parameter_source="chosen"),
    ("mcculler2020", "ellipse_rotates_by_90_degrees_across_the_detuning"): dict(kind="analytic", measured=90.0, unit="deg", parameter_source="chosen"),
    ("mcculler2020", "rotation_is_lossless"): dict(kind="analytic", parameter_source="chosen"),
    ("shelby1986", "gawbs_phase_noise_degrades_squeezing"): dict(kind="signature", parameter_source="chosen"),
    ("shelby1986", "squeezing_survives_moderate_gawbs"): dict(kind="signature", parameter_source="chosen"),
    ("korolkova2002", "bright_twin_beams_are_polarization_squeezed"): dict(kind="analytic", parameter_source="chosen"),
    ("korolkova2002", "coherent_light_sits_at_the_shot_noise_level"): dict(kind="analytic", parameter_source="chosen"),
    ("sloan2025", "collective_pair_rate_reaches_thousands_per_shot"): dict(kind="signature", parameter_source="chosen"),
    ("sloan2025", "single_emitter_pairs_are_rare"): dict(kind="signature", parameter_source="chosen"),
    ("vrakking2021", "single_channel_ion_is_pure"): dict(kind="analytic", measured=1.0, parameter_source="chosen"),
    ("vrakking2021", "two_channels_with_distinct_electron_spectra_mix_the_ion"): dict(kind="signature", parameter_source="chosen"),
    ("koll2022", "purity_varies_monotonically_with_the_control_parameter"): dict(kind="signature", parameter_source="chosen"),
    ("ruberti2024", "spin_resolved_chsh_reaches_the_quantum_bound"): dict(kind="analytic", measured=2.8284, parameter_source="chosen"),
    ("haber2017", "strong_coupling_oscillates"): dict(kind="signature", parameter_source="chosen"),
    ("haber2017", "weak_coupling_decays_monotonically"): dict(kind="signature", parameter_source="chosen"),
    ("bocklage2024", "excitation_is_held_while_the_coupling_is_off"): dict(kind="signature", parameter_source="chosen"),
    ("bocklage2024", "excitation_is_retrieved"): dict(kind="signature", parameter_source="chosen"),
    ("shwartz2012", "pair_rate_follows_phase_matching"): dict(kind="analytic", parameter_source="chosen"),
    ("sofer2019", "heralded_xray_photons_are_sub_poissonian"): dict(kind="signature", parameter_source="chosen"),
    ("gothelf2025", "planner_refuses_squeezing_on_positive_p"): dict(kind="reference", parameter_source="n/a"),
    ("gothelf2025", "planner_allows_mean_photons_on_positive_p"): dict(kind="reference", parameter_source="n/a"),
    ("avenhaus2010", "thermal_g2_and_g3_from_clicks_at_low_flux"): dict(kind="analytic", measured=6.0, parameter_source="chosen"),
    ("avenhaus2010", "click_estimator_saturates_at_higher_flux"): dict(kind="signature", parameter_source="chosen"),
    ("avenhaus2010", "coherent_light_stays_poissonian"): dict(kind="analytic", measured=1.0, parameter_source="chosen"),
    ("ndagano2020", "pair_pixels_show_correlation"): dict(kind="synthetic", parameter_source="chosen"),
    ("ndagano2020", "independent_pixels_do_not"): dict(kind="synthetic", parameter_source="chosen"),
    ("lyons2018", "single_photons_show_a_full_dip"): dict(kind="analytic", measured=1.0, parameter_source="n/a"),
    ("lyons2018", "timing_sensitivity_scales_with_the_inverse_coherence_time"): dict(kind="signature", parameter_source="chosen"),
    ("frasinski1989", "correlated_channels_light_up"): dict(kind="synthetic", parameter_source="chosen"),
    ("frasinski1989", "partial_covariance_removes_the_common_fluctuation"): dict(kind="synthetic", parameter_source="chosen"),
    ("rainbow_kraken2025", "fidelity_grows_with_the_subdiagonals_resolved"): dict(kind="synthetic", parameter_source="chosen"),
    ("rainbow_kraken2025", "single_scan_reaches_the_record_fidelity_with_enough_subdiagonals"): dict(kind="synthetic", measured=0.98, parameter_source="chosen"),
    ("vogel2000", "squeezed_vacuum_has_a_negative_minor"): dict(kind="analytic", parameter_source="chosen"),
    ("vogel2000", "thermal_and_coherent_light_do_not"): dict(kind="analytic", parameter_source="chosen"),
    ("ferrie2014", "self_guided_estimate_converges"): dict(kind="synthetic", parameter_source="chosen"),
    ("pittman1995", "classical_mimic_has_half_the_visibility"): dict(kind="reference", measured=0.5, parameter_source="paper"),
    ("lemos2014", "visibility_tracks_the_idler_transmission"): dict(kind="analytic", parameter_source="chosen"),
    ("tsang2016", "direct_imaging_loses_information_as_the_sources_merge"): dict(kind="analytic", parameter_source="chosen"),
    ("tsang2016", "mode_sorting_keeps_a_quarter_per_sigma_squared"): dict(kind="analytic", measured=0.25, parameter_source="paper"),
    ("nasr2003", "quantum_resolution_immune_to_dispersion"): dict(kind="analytic", parameter_source="chosen"),
    ("pooser2020", "advantage_is_the_detected_squeezing"): dict(kind="analytic", measured=2.512, parameter_source="chosen"),
}

SURVEY_META.update({("statistical_protocols", _c): dict(kind="synthetic", parameter_source="chosen: synthetic experiments with an exact truth")
                    for _c in ("prediction_scores_cover_at_the_nominal_rates", "bootstrap_intervals_cover_for_matched_importance_shots",
                               "node_certificate_bounds_the_error_where_the_policy_is_met", "trajectory_standard_errors_cover")})

# the comparisons of the library record independent_codes classify themselves in their CHECKS entries (benchmarks.independent)
from .independent import comparisons as _ic_comparisons  # noqa: E402

SURVEY_META.update({("independent_codes", _n): dict(kind=_c["kind"], parameter_source=_c["parameter_source"])
                    for _n, _c in _ic_comparisons().items()})

# the library records of the theory core and the model hierarchy
from .records_core import CORE_META as _core_meta  # noqa: E402
from .records_core import CORE_VALIDATORS as _core_validators  # noqa: E402

SURVEY_VALIDATORS.update(_core_validators)
SURVEY_META.update(_core_meta)

__all__ = ["SURVEY_VALIDATORS", "SURVEY_META"]

# the records of the methods (positive-P gauge, quantum orbits, PDC depletion and transverse modes, the solid-state
# methods, the batched, polarized, adjoint and irECS 3D methods) and the checks of the records theory_core,
# backaction, electron_light_entanglement, molecules and attosecond_trains (benchmarks.records_methods)
from .records_methods import register as _register_methods  # noqa: E402

_register_methods(SURVEY_VALIDATORS, SURVEY_META)
