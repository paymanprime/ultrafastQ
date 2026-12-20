# SPDX-License-Identifier: MIT
"""The model hierarchy: levels, their domains, parents and calibrations, and a report of which levels apply to a
scenario.

A :class:`Level` names a model of the library (a dotted path, resolved only on demand so that this registry imports no
physics module), the approximations it makes, the domain in which it is meant to be used (a function of a
:class:`Scenario`, with its statement in words), the levels it is calibrated or validated against, the calibration map
it carries, its validation records, the observables it provides and a relative cost class (1 cheapest, 5 most
expensive).  Expected accuracies come from the consistency matrix (:mod:`hierarchy.consistency`), never from the level's
own claims.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

__all__ = ["Scenario", "Level", "register_level", "get_level", "list_levels", "hierarchy_report", "plasma_phase"]

AU_INTENSITY = 3.50944758e16


@dataclass(frozen=True)
class Scenario:
    """What a question is about: the system, the driver and (for jets and films) the medium."""
    system: str = "atom"                    # atom | molecule | solid | jet | source ("macroscopic" is read as "jet")
    species: str = "H"
    ionization_potential: float = 0.5       # a.u.
    wavelength_nm: float = 800.0
    intensity_wcm2: float = 2e14            # peak intensity (single shot) or mean intensity (ensembles)
    n_cycles: float = 8.0                   # field envelope, sin^2
    photon_number: Optional[float] = None   # mean photons of the driver mode, where few-photon physics is asked about
    pressure_mbar: Optional[float] = None
    length_mm: Optional[float] = None
    n_modes: float = 1.0                    # BSV modes

    @property
    def omega(self) -> float:
        return 45.5634 / float(self.wavelength_nm)

    @property
    def field_au(self) -> float:
        return float(np.sqrt(self.intensity_wcm2 / AU_INTENSITY))

    @property
    def keldysh(self) -> float:
        return float(self.omega * np.sqrt(2 * self.ionization_potential) / max(self.field_au, 1e-30))

    @property
    def cutoff_order(self) -> float:
        return float((self.ionization_potential + 3.17 * self.field_au**2 / (4 * self.omega**2)) / self.omega)


@dataclass(frozen=True)
class Level:
    id: str
    model: str                                  # "module:attribute" or "external:<code>"
    approximations: tuple
    domain: Callable[[Scenario], bool]
    domain_text: str
    parents: tuple = ()
    calibration: Optional[str] = None
    records: tuple = ()
    observables: tuple = ()
    cost: int = 3
    notes: str = ""

    def resolve(self):
        """The model object (class or function); ``None`` for external levels."""
        if self.model.startswith("external:"):
            return None
        mod, attr = self.model.split(":")
        return getattr(importlib.import_module(mod), attr)


_LEVELS: dict = {}


def register_level(level: Level, replace: bool = False) -> Level:
    if level.id in _LEVELS and not replace:
        raise ValueError(f"level {level.id!r} is already registered")
    _LEVELS[level.id] = level
    return level


def get_level(level_id: str) -> Level:
    return _LEVELS[level_id]


def list_levels() -> list:
    return sorted(_LEVELS)


def plasma_phase(pressure_mbar: float, length_mm: float, ionization_fraction: float, wavelength_nm: float = 800.0,
                 temperature_k: float = 293.0) -> float:
    """Phase that the plasma of an ionized gas column imprints on the driver, (omega / 2c)(n_e / n_c) L, with
    n_e = eta n_gas and the critical density n_c = eps0 m omega^2 / e^2 (SI).  It measures driver reshaping; the thin
    target of ``propagation.macroscopic_bsv`` neglects it."""
    eps0, me, e, kB, c = 8.8541878128e-12, 9.1093837015e-31, 1.602176634e-19, 1.380649e-23, 299792458.0
    w = 2 * np.pi * c / (float(wavelength_nm) * 1e-9)
    n_c = eps0 * me * w**2 / e**2
    n_gas = float(pressure_mbar) * 100.0 / (kB * float(temperature_k))
    return float(w / (2 * c) * float(ionization_fraction) * n_gas / n_c * float(length_mm) * 1e-3)


def _ionization_fraction(s: Scenario) -> float:
    from ..strong_field.calibration import pulse_depletion
    model = "ppt_exact" if abs(s.ionization_potential - 0.5) < 1e-9 else "ppt_p"
    return float(pulse_depletion(s.intensity_wcm2, s.ionization_potential, s.omega, s.n_cycles, model)[0])


def _thin_target_ok(s: Scenario) -> bool:
    if s.system != "jet" or s.pressure_mbar is None or s.length_mm is None:
        return False
    return plasma_phase(s.pressure_mbar, s.length_mm, _ionization_fraction(s), s.wavelength_nm) <= 0.1


def _propagated_jet(s: Scenario) -> bool:
    """A gas jet with a stated pressure and length, whatever its plasma phase (the levels that propagate the fields).
    ``system="macroscopic"`` is read as ``"jet"``."""
    return s.system in ("jet", "macroscopic") and s.pressure_mbar is not None and s.length_mm is not None


def _stored_3d(s: Scenario) -> bool:
    """Where the 3D level has stored runs (the 3D hydrogen ensemble, trajectory-level, Qprop noble-gas and native 3D
    TDSE runs)."""
    if s.species == "H":
        at_800 = abs(s.wavelength_nm - 800) < 5 and any(abs(s.n_cycles - n) < 1e-9 for n in (4.0, 8.0, 16.0, 32.0))
        at_1600 = abs(s.wavelength_nm - 1600) < 10 and abs(s.n_cycles - 8) < 1e-9
        return bool((at_800 or at_1600) and s.intensity_wcm2 <= 1.2e15)
    if s.species == "Ar" and abs(s.wavelength_nm - 1600) < 10 and abs(s.n_cycles - 13) < 1e-9:      # the headroom and replica runs at 1600 nm
        return bool(s.intensity_wcm2 <= 1.0e15)
    if s.species in ("Ar", "Xe"):
        return bool(abs(s.wavelength_nm - 800) < 5 and abs(s.n_cycles - 8) < 1e-9 and s.intensity_wcm2 <= 1.5e15)
    return False


def _register_defaults():
    atom = lambda s: s.system in ("atom", "jet")                               # noqa: E731
    register_level(Level(
        "atoms/3d-sae", "ultrafastq.media.tdse3d:TDSEAtom3D",
        ("single active electron", "dipole", "length or velocity gauge", "model potentials of the rare gases (Tong-Lin)"),
        lambda s: atom(s) and _stored_3d(s),
        "stored 3D runs (8-cycle sin^2 pulses unless stated): hydrogen at 800 nm up to 1.2e15 W/cm^2, and its depletion at 4, 16 "
        "and 32 cycles and at 1600 nm; argon and xenon (closed p shells) at 800 nm up to 1.5e15 W/cm^2; argon at 1600 nm, 13 "
        "cycles, up to 1e15 W/cm^2 (the headroom and replica runs of 2026-10-15)",
        (), None, ("tdse3d_hydrogen", "tdse3d_native", "tdse3d_saturation", "tdse3d_against_qprop", "tdse3d_against_scid",
                   "tdse3d_clamp_factor", "quantum_driver_bunching", "photoelectron_plateau_3d", "two_centre_minimum_3d",
                   "two_colour_even_harmonics", "qrs_against_3d", "coulomb_orbits_against_3d", "attoclock_3d",
                   "consistency_matrix"),
        ("depletion", "ionization", "spectrum", "end"), 5,
        "the native solver, against Qprop 3.2 in the 3D hydrogen ensemble runs, Qprop noble-gas runs and native 3D TDSE runs (I_sat of hydrogen within 0.03 %, the "
        "rows within 0.02 order, argon's I_sat within 0.4 %); the output is sampled by the headroom of the cutoff; "
        "with it the node ensembles lie within 0.1 order of Qprop's (the headroom and replica runs of 2026-10-15), and the 800 nm calibration of 3D "
        "argon transfers to 1600 nm within 1.1 % in I_sat; against SCID-TDSE within 0.07 dB and against Qprop's "
        "harmonics of He and Ar within 0.3-0.9 dB, 1.1 dB for argon at 1600 nm and 0.8e14 W/cm^2; hydrogen with the full "
        "Coulomb tail on irECS, converged in l_max and dt, as the reference of the Coulomb orbits"))
    register_level(Level(
        "atoms/1d-softcore", "ultrafastq.media.tdse1d:TDSEAtom1D", ("one dimension", "soft-core potential", "dipole"),
        lambda s: atom(s), "any atom (soft-core parameter set by I_p); known to over-ionize", ("atoms/3d-sae",), None,
        ("tdse3d_hydrogen", "quantum_driver_bunching", "consistency_matrix"), ("spectrum", "end", "ionization", "photoelectrons"), 3,
        "over-ionizes 12, 5, 3.5 and 2.3 times at 1-2.5e14 W/cm^2 against 3D hydrogen (consistency matrix)"))
    register_level(Level(
        "atoms/cylindrical", "ultrafastq.qedhhg.cylindrical:CylindricalAtom",
        ("one electron in three dimensions", "azimuthal quantum number m = 0 (linear polarization)",
         "Coulomb potential with a core parameter fitted to the exact I_p", "dipole", "length gauge"),
        lambda s: atom(s) and s.species == "H",
        "hydrogen-like atoms (s ground state) in linearly polarized fields; alone or coupled to two quantized harmonic modes",
        ("atoms/3d-sae",), None, ("cylindrical_qed", "consistency_matrix"),
        ("spectrum", "ionization", "depletion", "harmonic photon statistics"), 3,
        "ionization within 4 % and plateau peaks within 1 dB rms of 3D hydrogen at 1-2.5e14 "
        "W/cm^2 (consistency matrix), where the 1D soft-core atom over-ionizes 2.3-12 times; its QED coupling reproduces "
        "the classical dipole at first order"))
    register_level(Level(
        "atoms/sfa", "ultrafastq.media.targets:GasJet",
        ("single active electron", "strong-field approximation", "no Coulomb in the continuum", "depletion by ground-state survival"),
        lambda s: atom(s) and s.keldysh <= 1.5, "Keldysh parameter up to 1.5 (tunnelling to intermediate regime)",
        ("atoms/3d-sae",), "rates/hydrogen_800nm_8c_ppt_exact",
        ("lewenstein1994", "tdse3d_hydrogen", "photoelectrons", "harmonic_state", "cutoff_fluctuations2026", "clamp_factor_estimators",
         "photoelectron_plateau_3d", "consistency_matrix"), ("spectrum", "end", "ionization", "depletion"), 2,
        "absolute levels depend on the rate model; calibrated rates where a map exists: hydrogen at 4-32 cycles (800 nm) and 8 "
        "cycles (1600 nm), argon and xenon at 8 cycles (800 nm) and argon at 13 cycles (1600 nm), against the native 3D TDSE "
        "(strong_field.calibration.list_rate_calibrations); the PPT p-shell rate saturates 24 % (argon) and 17 % (xenon) "
        "below the 3D atom"))
    register_level(Level(
        "atoms/orbit-model", "ultrafastq.semiclassical.clamp_theory:clamp_factor_orbit",
        ("half-cycle cutoff orbits", "depletion weights", "Airy tails", "action-phase coherence"),
        lambda s: atom(s) and s.n_cycles <= 100, "pulses up to 100 cycles", ("atoms/sfa",), None, ("photoelectrons", "consistency_matrix"),
        ("clamp factor", "electron clamp factor"), 1,
        "against the native 3D TDSE runs' unbiased c (consistency matrix): within 4.7 % rms at 16 and 32 cycles with the "
        "peak-envelope end, 15 % low at 8 cycles; from the dense spectrum within 6.4 % rms at 8 cycles, too coherent beyond"))
    register_level(Level(
        "fewmode/qed-fock", "ultrafastq.qedhhg:HarmonicModeQED",
        ("one-dimensional electron", "soft-core potential", "two quantized harmonic modes", "Fock truncation"),
        lambda s: atom(s) and (s.photon_number is None or s.photon_number <= 7), "harmonic photon numbers within the Fock cutoff",
        ("atoms/1d-softcore",), None, ("harmonic_state", "qed_expansion_routes"), ("harmonic photon statistics", "g2", "squeezing", "entanglement"), 4,
        "the seven-quanta ratio certified in the Fock cutoff and, from the stationary ground state, in the grid "
        "(docs/gen_fock_convergence.py)"))
    register_level(Level(
        "fewmode/qed-singlemode", "ultrafastq.qedhhg:SingleModeQED",
        ("one-dimensional electron", "one quantized driver mode on a quadrature grid"),
        lambda s: atom(s) and s.photon_number is not None and s.photon_number <= 400, "driver photon numbers up to about 400",
        ("atoms/1d-softcore",), None, ("qed_expansion_routes",), ("dipole", "harmonic amplitudes"), 4,
        "the exact reference of the expansion routes: at 109 driver photons the order-0 Wigner route agrees within 5 % at H3-H5, "
        "not yet at H7-H9 (the native 3D TDSE runs of 2026-10-09); at 196 photons the order-2 route within 1.3-14.5 % at H3-H9 (the headroom and replica runs); at "
        "the same field with 784 photons H3-H5 within 5 %, H7 and H9 not (the converged-plateau runs of 2026-10-22)"))
    register_level(Level(
        "solids/sbe-two-band", "ultrafastq.theory.sbe_quantum:sbe_spectrum",
        ("two bands", "band basis", "length gauge", "dephasing time T2"), lambda s: s.system == "solid",
        "two-band crystals with model band structures", (), None, ("solids",), ("spectrum",), 2,
        "the multi-band Wannier-basis solver is the level solids/sbe-multiband"))
    register_level(Level(
        "solids/sbe-multiband", "ultrafastq.solids.medium:CrystalMedium",
        ("tight-binding (Wannier) bands", "velocity gauge", "dephasing T2, relaxation T1", "no propagation in the crystal"),
        lambda s: s.system == "solid", "crystals with a tight-binding model; fields below the damage threshold",
        ("solids/sbe-two-band",), None, ("solids", "solid_zone_average"), ("spectrum", "conduction population"), 2,
        "gauge equivalence with the length gauge to 1e-4 (CF); published spectra and the Rasputnyi protocol pending"))
    register_level(Level(
        "solids/bsv-solid-model", "ultrafastq.qhhg.bsv_solid_hhg:harmonic_yield",
        ("power-law response fitted to coherent scans",), lambda s: s.system == "solid",
        "within the coherent calibration range of the fitted material", ("solids/sbe-two-band",), None, ("rasputnyi2024",),
        ("harmonic yield",), 1, "fitted, not computed (Rasputnyi level)"))
    register_level(Level(
        "macro/thin-target", "ultrafastq.propagation.macroscopic_bsv:focused_spectrum",
        ("no driver reshaping", "thin target", "incoherent radial shells", "Constant phase matching"), _thin_target_ok,
        "jets whose plasma phase (omega/2c)(n_e/n_c)L stays below 0.1 rad", ("macro/harmonic-rz",), "macro/thin-target",
        ("constant1999", "collective_emission", "consistency_matrix"),
        ("recorded end", "macroscopic spectrum"), 2, "full (r, z, t) propagation is the level macro/rzt; macro/harmonic-rz adds diffraction"))
    register_level(Level(
        "source/gamma", "ultrafastq.ensembles.estimators:GammaIntensityLaw",
        ("M equal modes", "undepleted pump", "Gamma intensity law"), lambda s: True,
        "BSV statistics of M equal modes", (), None, ("spasibko2017", "consistency_matrix"), ("intensity statistics",), 1,
        "parametric down-conversion with pump depletion is the level source/pdc"))
    register_level(Level(
        "macro/rzt", "ultrafastq.propagation.rzt:macroscopic_hhg_rzt",
        ("paraxial", "cylindrical symmetry", "SFA with depletion at every (r, z) on the local waveform"),
        _propagated_jet, "jets with a stated pressure and length: the propagated driver and time-resolved sources",
        ("propagation/uppe",), None, ("constant1999", "macroscopic_rzt", "uppe_against_luna", "consistency_matrix",
                                      "propagation_closed_forms"),
        ("harmonic field (r, z)", "far field"), 2,
        "Parseval in the thin limit (0.999-1.002); the source phase follows q times the Gouy phase of the driver; against the "
        "peak-intensity model (the native 3D TDSE runs of 2026-10-09) the coherent ends agree within two harmonics, the BSV ensemble end lies "
        "8 orders higher with the sources sampled by the headroom (the headroom and replica runs; 14 in the native 3D TDSE runs): open"))
    register_level(Level(
        "macro/harmonic-rz", "ultrafastq.propagation.harmonic_rz:propagate_harmonic",
        ("paraxial", "cylindrical symmetry", "prescribed nonlinear sources (no driver reshaping yet)", "no depletion of the driver"),
        _propagated_jet, "jets with a stated pressure and length: harmonic build-up with diffraction, dispersion and absorption for given sources",
        ("macro/rzt",), None, ("constant1999", "macroscopic_rzt", "consistency_matrix"), ("harmonic field (r, z)", "far field"), 2,
        "CF: plane-wave build-up, the Constant absorption formula and the Bjorklund integral of focused beams; the nonlinear "
        "driver (UPPE) pending"))
    register_level(Level(
        "source/pdc", "ultrafastq.bsv_source.high_gain:high_gain_pdc",
        ("coupled-mode Bogoliubov equations on a frequency grid", "mean-field pump depletion", "plane-wave pump"),
        lambda s: s.system == "source", "high-gain parametric down-conversion with a stated joint spectral amplitude",
        ("source/gamma",), None, ("spasibko2017", "iskhakov2012", "kern2026", "consistency_matrix"),
        ("Schmidt modes", "mode number", "photon statistics", "waveforms"), 2,
        "Schmidt decomposition with gain-dependent modes (bsv_source.gain_dependent); driver_from_source builds drivers"))
    # The SFA-level engines: the new rungs, each entering with its consistency cell
    register_level(Level(
        "atoms/uniform-orbits", "ultrafastq.semiclassical.uniform:uniform_spectrum",
        ("strong-field approximation", "short and long orbits of a monochromatic driver", "uniform (Airy) approximation of the pair",
         "uniform (Pearcey) approximation of three coalescing orbits (semiclassical.pearcey; omega + 2 omega drivers in "
         "semiclassical.two_colour)", "Lewenstein's Gaussian bound state (or none)"),
        lambda s: atom(s) and s.keldysh <= 1.5 and s.field_au**2 / (4 * s.omega**3) >= 4.0,
        "Keldysh parameter up to 1.5 and U_p/omega of 4 or more (the pair is seeded on the plateau)", ("atoms/sfa",), None,
        ("engines_uniform", "engines_pearcey", "consistency_matrix"), ("harmonic lines", "cutoff", "orbit-resolved amplitudes"), 1,
        "cell uniform-sfa-cutoff: within 13 % rms of the grid lines of the same model from 1.8 U_p through the cutoff to 30 dB below the plateau, "
        "where the stationary-phase pair diverges; its tail is the orbit model's Airy tail as U_p/omega grows. Cell uniform-sfa-two-colour-cusp "
        ": through the cusp of three orbits of an omega + 2 omega driver at U_p/omega = 120 the uniform "
        "(Pearcey) cluster deviates from the grid lines by 13 % rms (tolerance 15 %), the plain saddle sum by 0.7 rms; a fourth "
        "saddle joining (a swallowtail) is outside the form and is flagged"))
    register_level(Level(
        "atoms/qrs", "ultrafastq.semiclassical.qrs:qrs_response",
        ("the SFA's returning wave packet", "exact recombination and elastic scattering of a central potential",
         "single active electron (one orbital, m = 0)"),
        lambda s: atom(s) and s.keldysh <= 1.5 and s.species in ("H", "He", "Ne", "Ar", "Xe"),
        "the SFA's domain, for hydrogen and the Tong-Lin rare gases", ("atoms/sfa", "atoms/3d-sae"), None,
        ("engines_continuum", "qrs_against_3d", "photoelectron_plateau_3d", "consistency_matrix"),
        ("spectrum", "harmonic phase", "photoelectron plateau"), 2,
        "cell qrs-sfa-identity: the plane-wave identity and hydrogen's Coulomb-corrected SFA to 1e-9; the argon photoelectron plateau stays 5-10 "
        "times below the converged 3D with the exact elastic cross-section (the re-score of sfa-3d-photoelectron-plateau with "
        "the converged-plateau runs), 5.5-8.6 times with the Coulomb tail cut at 20 a.u.; harmonics of He and Ar 3.4-4.6 dB rms from "
        "3D (cell qrs-3d-harmonics, the QRS, SCID and GPU runs)"))
    register_level(Level(
        "source/atomic-kernel", "ultrafastq.sources.atomic:tdse_source",
        ("one-dimensional electron", "second order in the light-matter coupling", "connected two-time dipole kernel"),
        lambda s: atom(s), "any atom of the 1D grid; weak coupling to the harmonic modes", ("fewmode/qed-fock",), None,
        ("engines_source", "engines_sources_protocol", "consistency_matrix"), ("harmonic photon statistics", "squeezing", "Gaussian entanglement"), 3,
        "cell atomic-source-qed-fock: the photon numbers of the exact two-mode QED wavefunction within 0.1 % at weak coupling; the second order fails "
        "where the continuum electron couples strongly (cavity lengths of 1e6 a.u.)"))
    register_level(Level(
        "external/qprop-3d", "external:qprop", ("single active electron", "velocity gauge", "Numerov grid", "i-SURFV"),
        lambda s: atom(s) and _stored_3d(s), "the stored Qprop runs (hydrogen, argon)", (), None,
        ("tdse3d_against_qprop", "tdse3d_native", "tdse3d_saturation", "tdse3d_clamp_factor", "consistency_matrix"), ("depletion", "end", "photoelectrons"), 5,
        "Qprop 3.2 (Bauer and Koval 2006; Mosert and Bauer 2016), an independent code: the cells 3d-qprop-* of the matrix"))
    # the independent codes of the long runs (records tdse3d_against_scid, tdcis_xenon_hhg, uppe_against_luna and
    # coulomb_orbits_against_3d)
    register_level(Level(
        "external/scid-tdse", "external:scid", ("single active electron", "velocity gauge", "uniform radial grid",
                                               "spherical-harmonic expansion"),
        lambda s: (atom(s) and s.species == "H" and abs(s.wavelength_nm - 800) < 5 and abs(s.n_cycles - 8) < 1e-9
                   and 1e14 <= s.intensity_wcm2 <= 2.5e14),
        "hydrogen at 800 nm, 8-cycle sin^2 pulses, 1.0-2.5e14 W/cm^2 (the QRS, SCID and GPU runs)", (), None,
        ("tdse3d_against_scid", "consistency_matrix"), ("spectrum", "depletion"), 5,
        "SCID-TDSE (Patchkovskii and Muller 2016, git 4efacf32), an independent code: cell scid-3d-live of the matrix (the "
        "native solver within 0.07 dB and 3e-4 in the ground population)"))
    register_level(Level(
        "external/rmt", "external:rmt", ("R-matrix with time dependence", "many-electron inner region, one-electron outer region",
                                        "close coupling of the residual-ion states"),
        lambda s: atom(s) and s.species == "Xe", "xenon's weak-pulse runs (the TDCIS, UPPE and orbit runs)", (), None,
        ("tdcis_xenon_hhg", "consistency_matrix"), ("photoabsorption cross-section", "dipole"), 5,
        "RMT (Brown et al. 2020, git b8090be), an independent code: the cells tdcis-xenon-*-rmt of the matrix, "
        "the reader takes the mid-step field of RMT's output)"))
    register_level(Level(
        "external/luna", "external:luna", ("unidirectional pulse propagation", "radial, field-resolved", "Kerr and plasma",
                                          "ADK or PPT ionization"),
        lambda s: _propagated_jet(s) and s.species == "Ar", "argon cells and jets: cell uppe-envelope-limit's cases and a 1-bar, 10-cm cell "
        "(the TDCIS, UPPE and orbit runs)", (), None, ("uppe_against_luna", "consistency_matrix"),
        ("on-axis intensity", "driver spectrum", "energy"), 5,
        "Luna.jl v0.6.2 (Brahms and Travers 2026), an independent code: the cells uppe-luna and uppe-luna-envelope-limit of "
        "the matrix (the argon cell consistent; uppe-envelope-limit within 1.8e-3 against 2e-4, the size of Luna.jl's own tolerance partner)"))
    register_level(Level(
        "external/etraj", "external:etraj", ("classical and semiclassical trajectory ensembles (CTMC, QTMC, SCTS)",
                                            "ADK tunnel exit", "single active electron"),
        lambda s: atom(s) and s.species == "H", "hydrogen photoelectrons in linearly polarized pulses (the TDCIS, UPPE and orbit runs)"
        "", (), None, ("coulomb_orbits_against_3d", "consistency_matrix"), ("photoelectron momentum maps", "Coulomb asymmetry"), 5,
        "eTraj.jl v1.0.0 (Zhu et al. 2025), an independent code: cell coulomb-orbits-etraj of the matrix (consistent with "
        "eTraj.jl's start distribution)"))
    register_level(Level(
        "atto/ata-bound", "ultrafastq.atto_interferometry.transient_absorption:dressed_kernel",
        ("bound singlets of helium (NIST energies, single-active-electron dipoles)", "XUV at first order", "IR to all orders",
         "a common linewidth", "thin medium"),
        lambda s: s.species == "He", "helium below its first ionization threshold", (), None, ("mor2026", "engines_fano"),
        ("transient absorption", "generated field"), 2, "the bound kernel of Mor et al. (rs-9463610)"))
    register_level(Level(
        "atto/ata-fano", "ultrafastq.atto_interferometry.fano:dressed_kernel_fano",
        ("the bound singlets with continuum pseudo-states near threshold", "direct-ionization background",
         "autoionizing states with Fano phases (Domke et al. 1996)", "no continuum-continuum coupling"),
        lambda s: s.species == "He", "helium below 70 eV", ("atto/ata-bound",), None, ("engines_fano", "consistency_matrix"),
        ("transient absorption", "Fano line shapes", "two-electron wave packets"), 2,
        "the bound kernel bit for bit without the continuum; the Fano line with its q and the 1.2 fs beat of sp2+ and sp3+"))
    register_level(Level(
        "ensemble/intensity", "ultrafastq.experiment:run_experiment", ("one peak intensity per shot",),
        lambda s: s.n_modes <= 1.0 + 1e-9, "exact for single-mode BSV (one spatial and one temporal mode)",
        ("ensemble/trajectory",), "ensemble/level", ("tdse3d_hydrogen", "clamp_factor_estimators"), ("ensemble spectrum", "end"), 2,
        "understates multimode ends by up to 13-23 orders at 0.35 I_sat (the Qprop noble-gas and experiment-facing clamp runs)"))
    register_level(Level(
        "ensemble/trajectory", "ultrafastq.experiment:run_experiment", ("Monte Carlo waveforms of M temporal modes",),
        lambda s: True, "any number of modes", (), None, ("clamp_factor_estimators", "engines_sampling"), ("ensemble spectrum", "end"), 3,
        "Monte Carlo error 0.3-4 orders at 384 waveforms; estimators reduce it. "
        "drivers.sampling draws the temporal modes by plain draws (ensemble_sampling's, bit for bit), paired strata of equal "
        "probability or uniform in the logarithm of the pulse energy, the exponential tilt or Gauss-Hermite nodes; cell "
        "drive-gamma-law: the pulse energies meet the Gamma law of M equal modes (k = M/2) within 4 standard errors"))
    # The atom and medium engines: the new rungs, each entering with its consistency cell
    # molecular QRS (qrs_molecular)
    # The atom and medium engines: molecular multichannel quantitative rescattering
    register_level(Level(
        "molecules/3d-sae", "ultrafastq.tdse3d.molecular:molecular_tdse_run",
        ("single active electron", "point-charge nuclei on the axis (exact Laplace multipoles)", "field along the axis (m = 0)",
         "Numerov partial waves, length gauge"),
        lambda s: s.system == "molecule" and s.species == "H2+", "H2+ aligned with the field (tilted: tdse3d.molecular_tilted)",
        (), None, ("molecules", "engines_qrs_molecular", "two_centre_minimum_3d"), ("dipole", "spectrum", "two-centre minimum"), 4,
        "record molecules: the H2+ energies against the exact values and PySCF; the gated two-centre minimum at 1.29 a.u. "
        "(R = 2, 780 nm, 2e14 W/cm^2), the higher level of cell qrs-molecular-3d-h2plus-minimum"))
    register_level(Level(
        "molecules/qrs", "ultrafastq.semiclassical.qrs_molecular:multichannel_response",
        ("the SFA's returning wave packet (one reference, or each channel's own)", "ionization amplitudes from MO-ADK or given",
         "channel phase -(I_p^c - I_p^0) tau of the short orbit", "plane-wave recombination dipoles unless an exact one is supplied",
         "linear molecules, the field in the plane of the axis", "no laser coupling of the ionic channels, no nuclear motion"),
        lambda s: s.system == "molecule" and s.keldysh <= 1.5,
        "linear molecules in the SFA's domain; minimum positions are quantitative only with an exact molecular continuum",
        ("atoms/qrs", "molecules/3d-sae"), None, ("engines_qrs_molecular", "two_centre_minimum_3d", "consistency_matrix"),
        ("spectrum", "harmonic phase", "orientation dependence", "aligned-ensemble spectrum", "minimum positions"), 2,
        "cell qrs-sfa-identity for molecules: the plane-wave identity to round-off and the atomic limit (hydrogen) to 1e-13; the H2+ minimum "
        "against the 3D molecular TDSE is documented (the plane-wave zero with the SFA's momentum lies 1.05 a.u. above it)"))
    # the atomic source in 3D (source3d)
    register_level(Level(
        "source/atomic-kernel-3d", "ultrafastq.sources.atomic3d:tdse3d_source",
        ("single active electron in a central potential (3D, one m)", "second order in the light-matter coupling",
         "connected two-time dipole kernel on source times, or one accumulator per mode",
         "trapezoid contraction with the modes"),
        lambda s: atom(s) and s.species in ("H", "He"),
        "hydrogen and helium (s valence) on the 3D grids; weak coupling to the harmonic modes; source times every 0.5 a.u. "
        "or finer, or at every step with the accumulator route (sources.atomic3d.mode_moments_3d)",
        ("atoms/3d-sae", "source/atomic-kernel"), None, ("engines_source3d", "atomic_kernel_3d", "consistency_matrix"),
        ("harmonic photon statistics", "squeezing", "Gaussian entanglement"), 5,
        "cell atomic-kernel-3d: the 3D solver's mean dipole bit for bit, the field-free kernel the sum over states of the same "
        "Hamiltonian within its round-off bound, positive semidefinite with the absorber; the second-order truncation rests "
        "on cell atomic-source-qed-fock (1D); coarser source times alias the ground state's continuum fluctuations into the modes (the "
        "accumulator route at every step does not)"))
    # manybody
    register_level(Level(
        "atoms/tdcis", "ultrafastq.manybody.tdcis:TDCIS",
        ("closed-shell Hartree-Fock reference", "single excitations (one hole, one particle)",
         "Coulomb coupling between all holes (interchannel)", "dipole, length gauge", "spin-orbit splitting of the holes only",
         "complex absorbing potential", "particle orbitals in the Fock eigenbasis below an energy cut"),
        lambda s: atom(s) and s.species in ("He", "Ne", "Ar", "Kr", "Xe"),
        "closed-shell rare gases (He, Ne, Ar, Kr, Xe), one hole at a time (no orbital relaxation, no double excitations); "
        "validated in linear response (photoabsorption, the xenon 4d giant resonance) and in weak pulses; strong-field "
        "runs are long runs",
        ("atoms/3d-sae",), None, ("engines_manybody", "tdcis_xenon_hhg", "consistency_matrix"),
        ("photoabsorption cross-section", "hole populations", "ion density matrix", "channel-resolved photoelectrons",
         "dipole"), 5,
        "cell tdcis-single-orbital (tdcis-single-orbital): one hole of a one-electron potential is the SAE TDSE to round-off; cell tdcis-xenon-giant-resonance "
        "(tdcis-xenon-giant-resonance): with interchannel coupling the xenon 4d resonance peaks at 109 eV, 44 eV wide "
        "(measured near 100 eV, about 40 eV), the only coupling that meets the criterion stated before the runs; the height depends on the "
        "gauge"))
    register_level(Level(
        "atoms/tdcis-intrachannel", "ultrafastq.manybody.tdcis:TDCIS",
        ("closed-shell Hartree-Fock reference", "single excitations (one hole, one particle)",
         "Coulomb coupling restricted to the active hole, j = i (Chen et al., Phys. Rev. A 91, 032503 (2015))",
         "dipole, length gauge", "complex absorbing potential", "particle orbitals in the Fock eigenbasis below an energy cut"),
        lambda s: atom(s) and s.species in ("He", "Ne", "Ar", "Kr", "Xe"),
        "the domain of atoms/tdcis (TDCIS with coupling=\"intra\"); misses the collective resonances that mix the holes",
        ("atoms/tdcis",), None, ("engines_manybody", "tdcis_argon_channels", "consistency_matrix"),
        ("photoabsorption cross-section", "hole populations", "ion density matrix", "channel-resolved photoelectrons",
         "dipole"), 5,
        "cell tdcis-xenon-giant-resonance (tdcis-xenon-giant-resonance): the xenon 4d resonance peaks at 85 eV, 8 eV wide, against 109 eV and 44 eV "
        "with interchannel coupling (measured near 100 eV, about 40 eV); j = i includes the hole's m, so the model is not "
        "rotationally invariant"))
    register_level(Level(
        "atoms/sae-polarization", "ultrafastq.manybody.core_polarization:PolarizedCoreSAE",
        ("single active electron", "induced dipole of the ionic core: the static term -alpha_c/(2 (r^2 + r_c^2)^2) and the "
         "screened coupling E z (1 - alpha_c/(r^2 + r_c^2)^(3/2)) (Brabec, Ivanov and Corkum, Phys. Rev. A 54, R2551 (1996))",
         "dipole, length gauge", "model potentials of the rare gases (Tong-Lin)"),
        lambda s: atom(s) and s.species in ("Ar", "Xe"),
        "the rare gases of the library's model potentials with a polarizable ionic core (Ar, Xe; krypton has no model "
        "potential); the polarizability alpha_c and the cutoff r_c are inputs (none is built in)",
        ("atoms/3d-sae",), None, ("engines_manybody", "consistency_matrix"),
        ("dipole", "spectrum", "ionization"), 5,
        "cell sae-polarization-zero (sae-polarization-zero): alpha_c = 0 reproduces the FE-DVR SAE run (TDSE3DFEDVR) bit for bit; switched on, "
        "the static term shifts the valence level by its first-order value"))
    # the Coulomb orbits
    register_level(Level(
        "atoms/coulomb-orbits", "ultrafastq.strong_field.orbits:coulomb_quantum_orbits",
        ("tunnelling at the complex SFA saddle (or its quasi-static limit)",
         "classical orbits in the laser and ionic fields from the tunnel exit",
         "semiclassical phase with the Kepler asymptote, stability prefactor and signed Maslov index",
         "the ionic potential under the barrier only through its Coulomb tail", "single active electron",
         "linear polarization (planar orbits; the quasi-static start also elliptical)"),
        lambda s: atom(s) and s.keldysh <= 1.5,
        "the SFA's tunnelling domain (Keldysh parameter up to 1.5): direct electrons and soft recollisions as quantum "
        "orbits, hard recollisions classically",
        ("atoms/sfa", "atoms/3d-sae"), None, ("engines_orbits", "coulomb_orbits_against_3d", "consistency_matrix"),
        ("photoelectron momentum maps", "orbit-resolved amplitudes", "Coulomb asymmetry", "classical rescattering plateau"),
        2,
        "cell coulomb-orbits-sfa-identity: the saddle-point SFA term by term for Z = 0 (8e-9) and as Z ln(1/Z) towards it; hydrogen at 800 nm and "
        "1e14 W/cm^2 against the 3D TDSE: envelope 0.19 decades and asymmetry 0.094 (3D 0.076), but Hellinger 0.26 "
        "against 0.2 (SFA 0.49; inconsistent), 0.23 against the 3D TDSE with the full Coulomb tail (the TDCIS, UPPE and orbit runs); "
        "argon's classical plateau within 1.2-2.5 of the converged 3D at 2 % precision, the Coulomb tail raising it 2.4-2.6 times; "
        "against eTraj.jl's runs consistent with its start distribution"))
    # nondipole
    # The atom and medium engines: photoelectrons beyond the dipole approximation
    register_level(Level(
        "atoms/nondipole", "ultrafastq.strong_field.nondipole:direct_amplitude",
        ("single active electron", "strong-field approximation, direct electrons, saddle points",
         "first-order nondipole vector potential A(t - z/c) (magnetic drift, light-front momentum)",
         "zero-range s state (or the Coulomb-tail prefactor nu)", "no Coulomb in the continuum"),
        lambda s: (atom(s) and s.keldysh <= 1.5
                   and ((s.field_au / s.omega) ** 2 / (2 * np.sqrt(2 * s.ionization_potential) * 137.036)) ** 2 <= 0.1),
        "the SFA's domain (Keldysh parameter up to 1.5), first order in 1/c: (A^2/(2 kappa c))^2 up to 0.1, the second-order "
        "terms against I_p/(3c)", ("atoms/sfa",), None, ("engines_nondipole", "photon_momentum_share", "attoclock_3d", "consistency_matrix"),
        ("longitudinal momentum", "photoelectron momentum distribution"), 1,
        "cell nondipole-dipole-limit: as c -> inf the saddle times, actions and amplitudes equal the closed forms of the "
        "dipole SFA within 1e-14 (tolerance 1e-11) and converge to them as 1/c. In the tunnelling limit the longitudinal "
        "maximum is A^2/(2c) + I_p/(3c), the coherent law of strong_field.radiation_pressure, on the ring |p| = |A| of "
        "circular light and I_p/(3c) for linear light at p = 0 (Klaiber et al. 2013); the maximum of the circular "
        "distribution lies I_p/(3c) above the coherent law. The 3D TDSE with the nondipole term is not in the library yet; "
        "tdse3d.attoclock backpropagates 3D wave packets (Ni et al. 2016)"))
    # response_table
    register_level(Level(
        "atoms/response-table", "ultrafastq.media.response_table:ResponseTable",
        ("the parent level's single-atom amplitudes tabulated at the nodes of a peak-intensity, CEP and wavelength grid",
         "Fourier coefficients of the Hann-windowed dipole acceleration at the exact harmonic frequencies",
         "cubic (or linear) interpolation of log-amplitude and unwrapped phase in ln I, periodic in the de-rotated CEP, "
         "cubic or linear in the wavelength", "the pulse shape the table was built with"),
        lambda s: atom(s), "inside the table's nodes, for the pulse shape it was built with: a surrogate of its parent level",
        ("atoms/sfa",), None, ("engines_response_table", "response_tables_3d", "consistency_matrix"),
        ("harmonic amplitude and phase", "focal averages", "interpolation error"), 1,
        "surrogate: its accuracy is that of its parent plus the interpolation error, which the leave-one-out estimate states "
        "and the cells measure: response-table-sfa-direct (focal averages of an 8-cycle short-orbit table within their bound "
        "of the direct SFA sums) and response-table-thin-target (the thin-target focal integral of the same single-atom "
        "grid within the table's estimate)"))
    # uppe
    register_level(Level(
        "propagation/uppe", "ultrafastq.propagation.uppe:propagate_uppe",
        ("unidirectional (forward waves)", "scalar field, linear polarization", "cylindrical symmetry",
         "instantaneous Kerr response (no delayed Raman)", "quasi-static instantaneous ionization rate, single ionization",
         "Drude electrons born at rest", "the Sellmeier index of the near infrared and visible"),
        _propagated_jet, "gas jets and cells with a stated pressure and length: the carrier-resolved driver with Kerr, plasma, "
        "ionization losses, self-steepening, space-time focusing and the drift energy of the electrons",
        (), None, ("engines_uppe", "uppe_against_luna", "consistency_matrix"),
        ("driver field (r, z, t)", "on-axis intensity", "fluence", "electron density", "driver spectrum", "energy"), 4,
        "cell uppe-envelope-limit (the UPPE against the (r, z, t) level) -- the envelope driver of macro/rzt "
        "approaches the UPPE as 1/(omega0 T) at fixed nonlinear phases, the energies differing by the electrons' drift "
        "energy; against Luna.jl (the TDCIS, UPPE and orbit runs) a 1-bar argon cell is consistent and the cases of cell uppe-envelope-limit differ by 1.8e-3 "
        "against 2e-4, of the size of Luna.jl's own tolerance partner"))
    # thick
    register_level(Level(
        "solids/maxwell-thick", "ultrafastq.solids.maxwell_thick:propagate_thick",
        ("one-dimensional Maxwell equations (normal incidence, one polarization)", "Yee grid, second order in dz and dt",
         "Lorentz-pole dispersion (Sellmeier formulas mapped exactly, or fitted poles)", "instantaneous chi2 and chi3",
         "velocity-gauge SBE cells (maxwell_film.SBEMedium) at every node"),
        lambda s: s.system == "solid",
        "crystals of any thickness at normal incidence; harmonic phases need |k_grid - k| L << 1 (grid_wavenumber)",
        ("solids/sbe-multiband",), None, ("engines_thick_crystals", "consistency_matrix"),
        ("transmitted field", "reflected field", "harmonic yield", "energy balance"), 4,
        "cell maxwell-thick-film-limit -- a one-node film equals maxwell_film.propagate_film "
        "to round-off (fields 8e-18 a.u., currents 1e-13 relative); second and third harmonics in LiNbO3 follow the grid's exact "
        "undepleted solution within 3e-5 and L^2 sinc^2 within 2e-4; thick SBE crystals of ZnO need a tight-binding model"))
    # dephasing_excitonic
    register_level(Level(
        "solids/sbe-bands", "ultrafastq.solids.sbe_bands:sbe_band_basis",
        ("band (Houston) basis in the moving frame", "length gauge", "bands and dipoles along one line of k, tabulated by "
         "parallel transport (the Zak phase spread over the loop) and interpolated linearly", "dephasing T2 and relaxation T1 "
         "in the band basis", "RK4 in time"),
        lambda s: s.system == "solid",
        "crystals along one line of k with non-degenerate bands (the dipoles diverge where bands cross)",
        ("solids/sbe-multiband",), None, ("solids", "engines_dephasing"),
        ("spectrum", "conduction population", "intraband and interband currents"), 2,
        "the Houston-gauge band solver, the reference of cell "
        "sbe-dephasing-houston; against the reference two-band solver within 1e-5 and the Wannier velocity gauge within "
        "1e-3 of the peak current (record solids)"))
    register_level(Level(
        "solids/dephasing", "ultrafastq.solids.dephasing:sbe_velocity_gauge_dephasing",
        ("tight-binding (Wannier) bands", "velocity gauge", "band-basis relaxation reduced inside near-degenerate subspaces "
         "(a tolerance, or the Gaussian weights of Thuemmler et al.)", "or dephasing gamma(|r|) of the orbital-basis density "
         "matrix on the Born-von Karman supercell", "frozen-phonon ensembles of uniform distortions"),
        lambda s: s.system == "solid", "crystals with a tight-binding model, band crossings and degeneracies included",
        ("solids/sbe-multiband",), None, ("engines_dephasing", "consistency_matrix"), ("spectrum", "conduction population"), 2,
        "cell sbe-dephasing-houston consistent -- the smooth operator against "
        "the Houston-gauge band solver at T2 = 200 a.u. within the solvers' step errors (2.0e-3 against 3.1e-3 of "
        "the peak current, second order); every variant has the coherent limit (2e-14) and a constant "
        "distance-dependent rate is the uniform operator (5e-14); at a 2.7 meV avoided crossing the plain operator's "
        "flat floor at orders 40-80 lies 53 times above the smooth operator's"))
    register_level(Level(
        "solids/excitonic", "ultrafastq.solids.excitonic:sbe_excitonic",
        ("tight-binding (Wannier) bands or two-band continuum models", "velocity gauge", "screened exchange (Fock) "
         "self-energy of point orbitals, the interaction truncated at the minimum image of the Born-von Karman supercell",
         "no Hartree (local-field) term", "static screening"),
        lambda s: s.system == "solid",
        "crystals and two-band continuum models with a model interaction (1D soft Coulomb, 2D Coulomb, Rytova-Keldysh)",
        ("solids/sbe-multiband", "solids/dephasing"), None, ("engines_excitonic", "hbn_excitons", "consistency_matrix"),
        ("spectrum", "conduction population", "exciton energies"), 3,
        "cell excitonic-sbe-identity consistent -- without interaction "
        "sbe_velocity_gauge bit for bit; the weak-field exciton line is the linearized eigenvalue on the same grid "
        "(2.3e-7 hartree after Richardson extrapolation, against a Tamm-Dancoff shift of 1.5e-5); the 2D 1s binding "
        "extrapolates to 3.9985 Ry* (closed form 4; 3.9946 at a box of half-width 64)"))
    # the stochastic spectroscopy
    register_level(Level(
        "atto/ata-ghost", "ultrafastq.expdata.stochastic_spectroscopy:ata_ghost",
        ("the bucket regression: one local response per incident channel", "Tikhonov regularization at the L-curve corner",
         "shot-resolved incident spectra; the transmitted energy in a window unresolved"),
        lambda s: s.species == "He",
        "helium below its first ionization threshold, with incident spectra that fluctuate within the window (multimode "
        "BSV harmonics)", ("atto/ata-bound",), None, ("engines_stochastic", "consistency_matrix"),
        ("transient absorption from unresolved buckets", "resolution matrix of the inversion"), 2,
        "cell ata-ghost-local -- with a local response the bucket route equals the resolved "
        "transmission of the same shots through the resolution matrix (2e-6); cell ata-ghost-dressed (documented) -- the "
        "IR-dressed response mixes frequencies and the two routes differ by about 1 %, whatever the number of shots"))
    # The molecular and uncertainty engines and the nondipole 3D TDSE, each entering with its cells (supermodes-gaussian-
    # limit, supermodes-fock-core, maxwell-bloch-linear-closure, tdcasscf-singles-tdcis, molecular-channels-trecx,
    # tddft-tdcis, nondipole-3d-longitudinal)
    source = lambda s: s.system == "source"                                     # noqa: E731
    register_level(Level(
        "fewmode/gaussian-multimode", "ultrafastq.gaussian_multimode.core:MultimodeGaussianState",
        ("Gaussian states of M bosonic modes (means and covariance)", "quadratic Hamiltonians as symplectic maps",
         "losses and detection as Gaussian channels"),
        source, "multimode squeezed light and parametric sources in their Gaussian (undepleted) limit",
        ("source/pdc",), None, ("supermodes", "consistency_matrix"),
        ("squeezing", "photon statistics", "covariance"), 1,
        "the Gaussian reference of cell supermodes-gaussian-limit"))
    register_level(Level(
        "fewmode/fock-exact", "ultrafastq.qhhg.supermodes:fock_evolve",
        ("every mode on a truncated Fock space", "the exact evolution of the cubic (chi2) Hamiltonian within the truncation"),
        lambda s: source(s) and (s.photon_number is None or s.photon_number <= 30),
        "two or three modes with mean photon numbers up to a few tens (the Fock cutoff of every mode)",
        (), None, ("supermodes", "consistency_matrix"), ("photon statistics", "squeezing", "non-Gaussianity"), 5,
        "the exact core of cell supermodes-fock-core: the degenerate OPA with its quantized pump on Fock spaces of "
        "40 x 28 states"))
    register_level(Level(
        "fewmode/supermodes", "ultrafastq.qhhg.supermodes:gif_evolve",
        ("quadratic and cubic (chi2) bosonic Hamiltonians: the degenerate OPA with its quantized pump and its multimode "
         "extensions", "the Gaussian interaction frame (Yanagimoto et al. 2022): the mean field and the Bogoliubov part exact, "
         "the non-Gaussian remainder on a truncated Fock space of the K principal (Bloch-Messiah) supermodes",
         "many time bins: matrix-product states with TDVP (tensornet)"),
        source, "parametric sources beyond the Gaussian limit (pump depletion, non-Gaussian statistics) while the frame's "
        "edge weight stays small", ("fewmode/gaussian-multimode", "fewmode/fock-exact"), None, ("supermodes", "consistency_matrix"),
        ("photon statistics", "squeezing", "Bloch-Messiah supermodes", "non-Gaussianity"), 3,
        "cell supermodes-gaussian-limit -- the Gaussian limit equals gaussian_multimode to "
        "round-off (7e-13 at 8 modes); cell supermodes-fock-core -- both supermodes meet the exact Fock evolution of the "
        "degenerate OPA within 5e-8 (the frame's edge weight 1e-11), one supermode within 1.6 % (an approximation); positive P "
        "and truncated Wigner agree at short times; at pump amplitude 100 the frame holds 121 states against the lab basis's "
        "1.6e5"))
    register_level(Level(
        "macro/maxwell-bloch-closure", "ultrafastq.propagation.maxwell_bloch:linear_closure",
        ("the linear (undepleted) regime of inverted emitters", "the two-point closure of the field's correlations, exact "
         "for a Gaussian field"),
        lambda s: s.system in ("jet", "source"), "media pumped into inversion while the upper population follows its decay "
        "(no depletion by the emission)", (), None, ("maxwell_bloch", "consistency_matrix"),
        ("emitted flux", "g2"), 1, "the reference of cell maxwell-bloch-linear-closure"))
    register_level(Level(
        "macro/maxwell-bloch", "ultrafastq.propagation.maxwell_bloch:simulate",
        ("two-level emitters (a lower-level decay optional) in slices along one axis", "the stochastic Maxwell-Bloch equations "
         "of Chuchurka et al. (2024), the Hermitian or the phenomenological noise", "one-dimensional forward propagation",
         "rotating-wave approximation"),
        lambda s: s.system in ("jet", "source"), "amplified spontaneous emission and superfluorescence of inverted media "
        "(X-ray lasing in gases and solids), from the spontaneous seed through gain to depletion",
        ("macro/maxwell-bloch-closure",), None, ("maxwell_bloch", "consistency_matrix"),
        ("emitted flux", "g2", "field object of the output"), 3,
        "cell maxwell-bloch-linear-closure -- in the linear regime both variants meet the "
        "two-point closure within |z| 2.0 and 0.9 % in the mean, g2 = 2 within 0.3 sigma; one emitter: the Hermitian variant "
        "is the exact cascade within 1 sigma, the phenomenological one doubles the flux at tau = 1; three emitters' photons "
        "within 3.7 % of the exact cascade"))
    register_level(Level(
        "atoms/tdcasscf", "ultrafastq.manybody.tdcasscf:TDCASSCF",
        ("two electrons (helium-like) in an active space of n spatial orbitals with full CI (TD-CASSCF of an active pair)",
         "partial waves on the FE-DVR grid and boundaries of TDCIS", "dipole, length gauge, linear polarization"),
        lambda s: atom(s) and s.species == "He", "helium (two-electron atoms); the active orbitals' partial waves up to the "
        "grid's l_max", ("atoms/tdcis",), None, ("tdcasscf", "consistency_matrix"),
        ("dipole", "energy", "polarizability"), 4,
        "cell tdcasscf-singles-tdcis -- the frozen-orbital singles of TD-CASSCF are TDCIS "
        "on the same virtual basis (5e-19 ||F|| off the diagonal, the dynamics within 1e-8); one orbital is TDHF (the "
        "difference falls as the step's fourth power); the CAS ladder approaches the exact helium energy variationally "
        "(CAS(2,14): -2.90184 against -2.90372) and its polarizability within 0.11 % (1.3848 against 1.38319)"))
    register_level(Level(
        "molecules/channels", "ultrafastq.manybody.molecular_channels:MolecularChannels",
        ("single-centre partial-wave expansion of the active electron on the FE-DVR grid",
         "Hartree-Fock channels of linear molecules, a frozen core from PySCF", "m conserved (linear polarization along "
         "the axis)"),
        lambda s: s.system == "molecule", "linear molecules (N2, CO) and atoms: single-centre channels in the haCC style",
        ("atoms/tdcis",), None, ("molecular_channels", "consistency_matrix"),
        ("polarizability", "photoionization cross-section", "orbital energies"), 4,
        "cell molecular-channels-atom-identity -- an atom's single-centre channels are TDCIS "
        "(the same Galerkin problem); N2's single-centre Hartree-Fock against PySCF converges with l_max; cell molecular-channels-trecx against "
        "tRecX's haCC is unavailable (haCC needs COLUMBUS data that are not public)"))
    register_level(Level(
        "external/trecx", "external:trecx", ("haCC: a hybrid of anti-symmetrized Gaussian-basis ionic states (from COLUMBUS) "
                                             "and a single-centre FE-DVR electron", "tSURFF spectra, irECS absorption"),
        lambda s: s.species in ("He", "N2", "CO"), "helium, N2 and CO (the independent-code runs)", (), None,
        ("molecular_channels", "consistency_matrix"), ("photoionization cross-section", "photoelectron spectrum", "dipole"),
        5, "tRecX (Scrinzi et al. 2022; haCC: Majety, Zielinski and Scrinzi 2015), an independent code: cell molecular-channels-trecx, pending"))
    register_level(Level(
        "external/tddft", "external:tddft", ("time-dependent density-functional theory on real-space grids",
                                             "adiabatic LDA or GGA exchange-correlation", "pseudopotentials"),
        lambda s: atom(s) and s.species in ("Ne", "Ar"), "neon and argon, a kick and the library's pulse (the independent-code runs "
        "on the cluster, cell tddft-tdcis)", (), None, ("tddft_adapters", "consistency_matrix"), ("dipole", "absorption spectrum"), 5,
        "Octopus (Tancogne-Dejean et al. 2020) or SALMON (Noda et al. 2019), independent codes read by "
        "benchmarks.independent.tddft_outputs and run by benchmarks.independent.runners: cell tddft-tdcis, pending"))
    register_level(Level(
        "atoms/3d-nondipole", "ultrafastq.tdse3d.nondipole3d:NondipoleAtom",
        ("single active electron", "the first-order nondipole terms in the multipolar gauge: the magnetic dipole -(E/2c) L_y "
         "and the electric quadrupole -(dE/dt / 2c) x z", "partial waves with |m| <= 1 on the FE-DVR grid", "linear polarization"),
        lambda s: atom(s) and s.species == "H", "hydrogen in linearly polarized pulses where the first-order terms suffice "
        "(the photon momentum's share of the photoelectron)", ("atoms/3d-sae",), None, ("nondipole_3d", "consistency_matrix"),
        ("longitudinal momentum", "photon-momentum sharing", "m-resolved populations"), 5,
        "the photon-momentum identity P_e + P_ion = W/c within 1 % (the magnetic half exact "
        "up to the absorber, the quadrupole half converging with l_max), the m = +-1 populations as 1/c^2; cell "
        "nondipole-3d-longitudinal (documented) -- the photoelectron's share of I_p/c against the nondipole SFA"))


_register_defaults()


def hierarchy_report(scenario: Scenario, observables: tuple = (), *, cells=None) -> dict:
    """Which levels apply to ``scenario`` and provide ``observables``, the accuracy their stored comparisons give, and
    the cheapest adequate level.  ``cells`` defaults to the stored consistency matrix."""
    from .consistency import consistency_matrix
    cells = consistency_matrix() if cells is None else cells
    rows = []
    for lid in list_levels():
        lv = _LEVELS[lid]
        try:
            applies = bool(lv.domain(scenario))
        except Exception as exc:                      # a domain that cannot be evaluated is not claimed
            applies, why = False, f"domain not evaluable: {exc}"
        else:
            why = lv.domain_text
        provides = [o for o in observables if o in lv.observables] if observables else list(lv.observables)
        acc = [{"cell": c.id, "against": c.higher, "observable": c.observable, "difference": c.difference, "status": c.status}
               for c in cells if c.lower == lid]
        rows.append({"level": lid, "applies": applies, "domain": why, "provides": provides, "cost": lv.cost,
                     "calibration": lv.calibration, "parents": list(lv.parents), "accuracy": acc})
    adequate = [r for r in rows if r["applies"] and (not observables or len(r["provides"]) == len(observables))]
    best = min(adequate, key=lambda r: r["cost"])["level"] if adequate else None
    return {"scenario": scenario, "observables": tuple(observables), "levels": rows, "recommended": best,
            "adequate": [r["level"] for r in sorted(adequate, key=lambda r: r["cost"])]}
