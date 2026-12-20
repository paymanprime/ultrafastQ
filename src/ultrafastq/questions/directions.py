# SPDX-License-Identifier: MIT
"""The questions of the research directions beyond the harmonic state: one entry point per direction, certified where
expensive.

Each question wraps an engine that its direction's validation record checks; ``evidence_of`` returns those records.
Certifiers refine one numerical parameter (nodes, shots, partial waves) and report convergence in the answer's
certificates (``uq.core.Certificate``).
"""
from __future__ import annotations

import math

import numpy as np

from ..scenario import Param
from ..uq.core import Certificate
from .core import (
    Question,
    QuestionNotApplicable,
    QuestionRoute,
    intensity_law_modes,
    register_question,
    register_question_route,
    requirement,
)

__all__ = ["DIRECTION_QUESTIONS"]

_AU_I = 3.50944758e16
_GRIDS: dict = {}


def _n_modes(sc) -> float:
    """The Gamma-law mode number of the driver (``core.intensity_law_modes``: twin-beam BSV and thermal light included)."""
    M = intensity_law_modes(sc)
    if not math.isfinite(M):
        raise QuestionNotApplicable("a coherent driver has no intensity fluctuations: this route averages over a Gamma intensity law")
    return M


def _coherent(sc) -> bool:
    return not math.isfinite(intensity_law_modes(sc))


def _sfa_grid(Ip, omega, n_cycles, rate_model="adk"):
    """The single-atom SFA grid with depletion at the target's rate model (cached per atom, pulse and rate model)."""
    from ..propagation.macroscopic_bsv import single_atom_grid
    key = (round(Ip, 6), round(omega, 6), float(n_cycles), str(rate_model))
    if key not in _GRIDS:
        _GRIDS[key] = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=Ip, omega=omega, n_cycles=n_cycles, pts_per_cycle=300,
                                       rate_model=str(rate_model))
    return _GRIDS[key]


def _cert(parameter, schedule, fn, tol, known=None):
    """Refine ``parameter`` over ``schedule``; ``known`` reuses values already computed (the answer's own setting)."""
    known = dict(known or {})
    vals = [float(known[s]) if s in known else float(fn(s)) for s in schedule]
    ok = len(vals) >= 2 and abs(vals[-1] - vals[-2]) <= tol
    return Certificate(parameter, tuple(schedule), tuple(vals), float(tol), bool(ok))


# --------------------------------------------------------------------------------------------------- driver back-action
def _driver_answer(sc, v, route, model, n_nodes=None):
    from ..propagation.macroscopic_bsv import _interp_log
    from ..qhhg.backaction_mixture import fixed_driver_validity, joint_driver_harmonic_mixture
    Ip, w = sc.target.ionization_potential, sc.driver.omega_au
    g = _sfa_grid(Ip, w, sc.driver.n_cycles, sc.target.param("rate_model"))
    col = int(np.argmin(np.abs(g["harmonics"] - v["order"])))
    mean_I = sc.driver.mean_intensity_wcm2
    S0 = _interp_log(g, np.array([mean_I]))[0][0, col]
    Y0 = v["detected_photons_at_mean"] / v["detection_efficiency"]

    def yld(I):
        I = np.clip(np.atleast_1d(np.asarray(I, float)), g["intensities"][0], g["intensities"][-1])
        return Y0 * _interp_log(g, I)[0][:, col] / S0

    def ion(I):
        I = np.clip(np.atleast_1d(np.asarray(I, float)), g["intensities"][0], g["intensities"][-1])
        return np.interp(np.log(I), np.log(g["intensities"]), g["eta_end"])
    coh = _coherent(sc)
    r = joint_driver_harmonic_mixture(yld, ion, int(v["order"]), mean_photons=float(sc.condition("photons_per_pulse")), mean_intensity_wcm2=mean_I,
                                      Ip=Ip, omega=w, n_atoms=v["n_atoms"], n_modes=1.0 if coh else _n_modes(sc), eta_d=v["detection_efficiency"],
                                      coherent=coh, n_nodes=int(n_nodes or v["n_nodes"]))
    fd = fixed_driver_validity(r["depletion_fraction"])
    y_pm = yld(mean_I * np.array([1.001, 0.999]))
    p_loc = float(np.log(y_pm[0] / y_pm[1]) / np.log(1.001 / 0.999))   # the local yield exponent (sets the coherent selection's sign)
    return {"value": r["u_given_click"], "extra": {"local_yield_exponent": p_loc, "shift_photons": r["shift"], "shift_paid_photons": r["shift_paid_photons"],
                                                   "depletion_fraction": r["depletion_fraction"], "fixed_driver": fd["verdict"]},
            "diagnostics": {"fixed driver (depletion < 1 %)": (r["depletion_fraction"], 0.01, fd["verdict"] == "valid")}}


def _driver_cert(sc, v, route, model, parts):
    n = int(v["n_nodes"])
    return (_cert("n_nodes", (n // 2, n, 2 * n), lambda k: _driver_answer(sc, v, route, model, n_nodes=k)["value"], 5e-3, known={n: parts["value"]}),), ()


# ------------------------------------------------------------------------------------------------------- photoelectrons
_CLAMP_NOTE = {
    "orbit": "orbit model with depletion weights. The SFA at the same definitions gives the level "
             "of c_e within the model term of 6 % for four-mode hydrogen and just beyond it for single-mode hydrogen, and 28 % below "
             "the orbit model for single-mode argon (record photoelectrons); in 3D (the converged-plateau runs of 2026-10-22) the depleted "
             "single-shot end grows 2.67 times from 0.35 to 1.4 I_sat at l_max 300 against the orbit model's 3.11, not converged "
             "in the surface (not the absorber: the xenon, RMT and absorber runs), and at 2.8 I_sat the shot has a floor, not an end; with the midpoint end "
             "(the authors' decision depleted_shot_end, docs/decisions.md) the 2.8 I_sat end grows 4.51 times from 0.35 I_sat "
             "against the orbit model's 5.58 and the SFA's 5.62",
    "sfa": "depleted SFA shots, alias-free, rescattering on the zero-range core along both directions of the axis (release "
           "2.16.0). Beyond a few I_sat the single-shot ends jump between a main plateau and its shoulders, so c_e depends on the "
           "single-shot grid there (docs/sfa_electron_clamp.py refines it); extra orbit_c_e_same_quadrature is the orbit model on the "
           "same nodes and shots"}


def _clamp_answer(sc, v, route, model, n_nodes=None):
    from ..strong_field.electron_clamp import electron_clamp_factor, sfa_clamp_factor
    rate = dict(sc.target.params).get("rate_model", "adk")
    if route == "sfa-shots":
        if v["measure"] != "half":
            raise QuestionNotApplicable("the SFA route computes the scale-free end (measure='half') only")
        r = sfa_clamp_factor(sc.target.ionization_potential, sc.driver.omega_au, sc.driver.n_cycles, rate, x=float(v["x"]),
                             n_modes=_n_modes(sc), n_nodes=int(n_nodes or v["n_nodes"]))
        return {"value": float(r["c_e"]), "extra": {"I_sat_model": r["I_sat"], "rate_model": rate, "ensemble_end": r["ensemble_end"],
                                                    "orbit_c_e_same_quadrature": r["orbit_c_e_same_quadrature"],
                                                    "rising_single_shots": r["rising_singles"]},
                "validity_note": _CLAMP_NOTE["sfa"],
                "provenance": {"single_shots": 9, "drive": _clamp_drive(sc, v, r["I_sat"], False)}}
    coh = _coherent(sc)
    r = electron_clamp_factor(sc.target.ionization_potential, sc.driver.omega_au, sc.driver.n_cycles, rate, n_modes=1.0 if coh else _n_modes(sc),
                              coherent=coh, xs=(float(v["x"]),), n_nodes=int(n_nodes or v["n_nodes"]), measure=v["measure"])
    c = next(iter(r["c_e"].values()))
    val = float(c["c_e"] if isinstance(c, dict) else c)
    return {"value": val, "extra": {"I_sat_model": r["I_sat"], "rate_model": rate, "coherent": coh}, "validity_note": _CLAMP_NOTE["orbit"],
            "provenance": {"drive": _clamp_drive(sc, v, r["I_sat"], coh)}}


def _clamp_drive(sc, v, i_sat, coherent):
    """The drive of the photoelectron routes: the scenario's driver law at the mean intensity x I_sat, with I_sat the intensity
    at which the pulse depletes 90 % of the ground state (the model's, at the driver's wavelength and pulse length); the
    scenario's own intensity completes the scenario only."""
    drive = {"kind": sc.driver.kind, "mean_intensity_wcm2": float(v["x"]) * float(i_sat),
             "wavelength_nm": float(sc.driver.wavelength), "n_cycles": float(sc.driver.n_cycles), "x": float(v["x"]),
             "reference": "saturation intensity I_sat (90 % of the ground state depleted)",
             "reference_intensity_wcm2": float(i_sat)}
    if not coherent:
        drive["n_modes"] = float(_n_modes(sc))
    return drive


def _clamp_cert(sc, v, route, model, parts):
    if route == "sfa-shots":                      # the SFA's shots cost minutes each: its certificates are docs/sfa_electron_clamp.py's
        raise QuestionNotApplicable("the SFA route is certified by docs/sfa_electron_clamp.py (nodes and the single-shot grid), not on request")
    n = int(v["n_nodes"])
    return (_cert("n_nodes", (n // 2, n, 2 * n), lambda k: _clamp_answer(sc, v, route, model, n_nodes=k)["value"], 0.05, known={n: parts["value"]}),), ()


# --------------------------------------------------------------------------------------------------------------- solids
_FBD: dict = {}


def _solid_answer(sc, v, route, model, n_nodes=None):
    from ..solids.clamp import breakdown_field, bsv_ensemble
    mat = sc.target.build()
    w = sc.driver.omega_au
    key = (sc.target.species, round(w, 6), int(v["n_k"]), int(v["pts_per_cycle"]))
    if v.get("breakdown_field_vpa") is not None:                    # a known breakdown field skips the bisection (provenance)
        _FBD[key] = float(v["breakdown_field_vpa"]) * 0.0194469
    elif key not in _FBD:                                           # the bisection at the ensemble's own numerical settings
        _FBD[key] = breakdown_field(mat, w, n_k=int(v["n_k"]), pts_per_cycle=int(v["pts_per_cycle"]))
    r = bsv_ensemble(mat, w, float(v["x"]), _FBD[key], list(range(1, int(v["max_order"]) + 1)), n_modes=_n_modes(sc),
                     n_nodes=int(n_nodes or v["n_nodes"]), n_cycles=sc.driver.n_cycles, pts_per_cycle=int(v["pts_per_cycle"]), n_k=int(v["n_k"]))
    orders = np.arange(1, int(v["max_order"]) + 1)
    above = orders > mat.band_model.gap_range()[0] / w
    shares = {}
    for kind in ("interband", "total"):
        S = np.asarray(r[f"ensemble_{kind}"], float)
        share_q = np.asarray(r[f"share_beyond_breakdown_{kind}"], float)
        if not (np.all(np.isfinite(S[above])) and np.all(np.isfinite(share_q[above]))):
            raise FloatingPointError("the Bloch equations diverged for the strongest shots: raise pts_per_cycle")
        shares[kind] = float(np.sum(share_q[above] * S[above]) / np.sum(S[above]))   # the share of the above-gap yield
    return {"value": shares["interband"],
            "extra": {"share_total": shares["total"], "end_interband": float(r["end_interband"]),
                      "end_total": float(r["end_total"]), "breakdown_field_vpa": _FBD[key] / 0.0194469},
            "validity_note": "one transverse line (k_perp = 0), which overstates the excitation; the zone average over 25 "
                             "lines keeps the share within 0.02, and the breakdown criterion sets its definition range (record "
                             "solid_zone_average; prediction solid_clamp_share)",
            "provenance": {"breakdown_field": "given" if v.get("breakdown_field_vpa") is not None else "bisection",
                           "drive": _solid_drive(sc, v)}}


def _solid_drive(sc, v):
    """The drive of the solids route: the scenario's BSV law at the mean intensity x I_bd, with I_bd the breakdown
    intensity of the material at the driver's wavelength; the scenario's own intensity completes the scenario only."""
    from ..utils import E0_au_to_intensity_wcm2
    key = (sc.target.species, round(sc.driver.omega_au, 6), int(v["n_k"]), int(v["pts_per_cycle"]))
    i_bd = float(E0_au_to_intensity_wcm2(_FBD[key]))
    return {"kind": sc.driver.kind, "mean_intensity_wcm2": float(v["x"]) * i_bd, "wavelength_nm": float(sc.driver.wavelength),
            "n_cycles": float(sc.driver.n_cycles), "n_modes": float(_n_modes(sc)), "x": float(v["x"]),
            "reference": "breakdown intensity I_bd", "reference_intensity_wcm2": i_bd}


def _solid_cert(sc, v, route, model, parts):
    n = int(v["n_nodes"])
    return (_cert("n_nodes", (n, 2 * n), lambda k: _solid_answer(sc, v, route, model, n_nodes=k)["value"], 0.01, known={n: parts["value"]}),), ()


# ------------------------------------------------------------------------------------------------------------ molecules
def _minimum_answer(sc, v, route, model, l_max=None):
    from ..tdse3d.molecular_spectra import single_trajectory_minimum
    centres = sc.target.build()["centres"]
    r = single_trajectory_minimum(centres, sc.driver.mean_intensity_wcm2, sc.driver.omega_au, l_max=int(l_max or v["l_max"]), dr=float(v["dr"]),
                                  r_abs=float(v["r_abs"]), width=float(v["width"]), dt=float(v["dt"]))
    excursion = float(np.sqrt(sc.driver.mean_intensity_wcm2 / _AU_I)) / sc.driver.omega_au**2
    # the drive of the route: a constant-amplitude sine of 1.25 cycles at the scenario's intensity and wavelength
    # (tdse3d.molecular_spectra.single_trajectory_spectra), its dipole gated to one half-cycle burst, whatever the
    # scenario's driver kind (its BSV serves the molecular question of even harmonics)
    drive = {"kind": "sine", "intensity_wcm2": float(sc.driver.mean_intensity_wcm2),
             "wavelength_nm": float(sc.driver.wavelength), "n_cycles": 1.25,
             "note": "constant amplitude, the dipole gated to one half-cycle burst: a single short trajectory"}
    return {"value": r["minimum_au"], "extra": {"depth": r["depth"], "bracket_au": r["bracket"], "fraction_of_bracket": r["fraction_of_bracket"],
                                                "Ip": r["Ip"], "excursion_bohr": excursion},
            "provenance": {"drive": drive},
            "diagnostics": {"inside the k R = pi bracket": (r["fraction_of_bracket"], 1.0, 0.0 <= r["fraction_of_bracket"] <= 1.0),
                            "the grid holds the excursion (r_abs >= 1.5 E0/omega^2)": (float(v["r_abs"]), 1.5 * excursion,
                                                                                        float(v["r_abs"]) >= 1.5 * excursion)}}


def _minimum_cert(sc, v, route, model, parts):
    L = int(v["l_max"])
    return (_cert("l_max", (L - 10, L), lambda k: _minimum_answer(sc, v, route, model, l_max=k)["value"], 0.05, known={L: parts["value"]}),), ()


def _even_answer(sc, v, route, model):
    from ..qhhg.noise_symmetry_breaking import forbidden_photons, h2plus_even_harmonic_response
    r = h2plus_even_harmonic_response(orders=[int(v["order"])], gate=float(v["gate"]))
    rho = float(v["relative_intensity"])
    m = 0.0 if v["mode"] == "thermal" else -np.exp(1j * float(v["squeeze_angle"])) * rho     # a macroscopic mode: |<a^2>| = n
    val = float(forbidden_photons(r["chi_plus"], r["chi_minus"], {"n": rho, "m": m}, vacuum_weight=0.0)[0] / abs(r["B0"][0]) ** 2)
    return {"value": val, "extra": {"mode": v["mode"], "relative_intensity": rho},
            "validity_note": "single half-cycle response of aligned H2+ at R = 2, 780 nm, 2e14 W/cm^2 (stored 3D runs); in 40-cycle 3D "
                             "runs the 400-sample bunching runs measured the even harmonic 4.55 times the registered prediction 877f0f4a "
                             "(1.135e-2 per eps^2 at relative intensity 1e-4): the half-cycle response understates it"}


# -------------------------------------------------------------------------------------------------- collective emission
def _jet(sc, v) -> dict:
    """The jet: the scenario's gas jet (pressure, length, waist, position) or, without one, the question's inputs
    (pressure 0.1 bar and length 1 mm by default, a thin target at focus); the gas is the target's species."""
    from ..propagation.phasematching import GAS_DELTA_N_800
    if sc.target.species not in GAS_DELTA_N_800:
        raise QuestionNotApplicable(f"no dispersion data for {sc.target.species!r} (phasematching: {sorted(GAS_DELTA_N_800)})")
    if sc.medium is not None and sc.medium.kind == "gas_jet":
        if v.get("pressure_bar") is not None or v.get("jet_length_mm") is not None:
            raise ValueError("the scenario's gas jet states the pressure and the length: do not give them as inputs as well")
        geo = sc.medium.si(sc.driver)
        return {**geo, "gas": sc.target.species, "medium": True}
    return {"pressure_bar": 0.1 if v.get("pressure_bar") is None else float(v["pressure_bar"]),
            "jet_length_m": 1e-3 * (1.0 if v.get("jet_length_mm") is None else float(v["jet_length_mm"])), "gas": sc.target.species,
            "medium": False}


def _g2_route(sc, v, model):
    if sc.medium is not None and sc.medium.kind == "gas_jet":
        geo = sc.medium.si(sc.driver)
        r = geo["jet_length_m"] / geo["z_R_m"]
        if r > 0.1 or abs(geo["jet_position_m"]) > 0.1 * geo["z_R_m"]:
            return ("focused-jet", f"the jet is not a thin target at focus (L/z_R = {r:.2f}, z0/z_R = {geo['jet_position_m'] / geo['z_R_m']:.2f})")
    return ("quantum-phase-matching", "a thin target at focus")


_JET_TABLES: dict = {}


def _jet_stats(sc, v, jet, q, *, n_nodes, n_r, n_z):
    """focused_jet_statistics with its table cached per geometry, shots' law and discretization (a different shot
    quadrature reuses it)."""
    from ..propagation.quantum_phase_matching import _shot_quadrature, focused_jet_statistics, focused_jet_table
    g = _sfa_grid(sc.target.ionization_potential, sc.driver.omega_au, sc.driver.n_cycles, sc.target.param("rate_model"))
    M = _n_modes(sc)
    kw = dict(w0_m=jet["w0_m"], jet_length_m=jet["jet_length_m"], jet_position_m=jet["jet_position_m"], pressure_bar=jet["pressure_bar"],
              gas=jet["gas"], wavelength_m=sc.driver.wavelength * 1e-9)
    if v["plasma"] == "none":
        raise QuestionNotApplicable("the focused jet keeps its plasma: plasma='peak' or 'end'")
    key = (id(g), tuple(sorted(kw.items())), q, n_r, n_z, int(v["n_table"]), float(sc.driver.mean_intensity_wcm2), M, v["plasma"])
    if key not in _JET_TABLES:
        I, _ = _shot_quadrature(sc.driver.mean_intensity_wcm2, M, 16, 1e-7)          # the range is that of every quadrature
        Ig = np.asarray(g["intensities"], float)
        I = np.minimum(I, Ig[-1])
        tab_I = np.geomspace(max(float(I.min()), float(Ig[0])), float(I.max()), int(v["n_table"]))
        _JET_TABLES[key] = focused_jet_table(g, [q], tab_I, model="lines", n_r=n_r, n_z=n_z, plasma=v["plasma"], **kw)
    return focused_jet_statistics(g, sc.driver.mean_intensity_wcm2, [q], n_modes=M, n_nodes=int(n_nodes), table=_JET_TABLES[key], **kw)


def _g2_answer(sc, v, route, model, n_nodes=None, n_r=None):
    from ..propagation.quantum_phase_matching import macroscopic_statistics
    g = _sfa_grid(sc.target.ionization_potential, sc.driver.omega_au, sc.driver.n_cycles, sc.target.param("rate_model"))
    jet = _jet(sc, v)
    q = int(v["harmonic"])
    if route == "focused-jet":
        if not jet["medium"]:
            raise QuestionNotApplicable("the focused-jet route needs the scenario's gas jet (waist, length, position)")
        r = _jet_stats(sc, v, jet, q, n_nodes=int(n_nodes or v["n_nodes"]), n_r=n_r or v["n_r"], n_z=v["n_z"])
        return {"value": float(r["macroscopic"]["g2"][0]),
                "extra": {"g2_thin_jet": float(r["thin"]["g2"][0]), "probability_clipped": float(r["probability_clipped"]),
                          "peak_ionization": float(np.max(r["table_peak_ionization"])), "geometry": r["geometry"]},
                "provenance": {"n_table": int(v["n_table"]), "n_r": r["geometry"]["n_r"], "n_z": r["geometry"]["n_z"],
                               "model": "lines (macroscopic_bsv.focused_spectrum)", "observable": "spectral density at q"}}
    r = macroscopic_statistics(g, sc.driver.mean_intensity_wcm2, [q], n_modes=_n_modes(sc), n_nodes=int(n_nodes or v["n_nodes"]),
                               pressure_bar=jet["pressure_bar"], length_m=jet["jet_length_m"], gas=jet["gas"],
                               wavelength_nm=sc.driver.wavelength, plasma="peak" if v["plasma"] == "none" else v["plasma"])
    return {"value": float(r["no_plasma" if v["plasma"] == "none" else "macroscopic"]["g2"][0]),
            "extra": {"g2_single_atom": float(r["single_atom"]["g2"][0]), "g2_no_plasma": float(r["no_plasma"]["g2"][0]),
                      "probability_clipped": float(r["probability_clipped"]), "pressure_bar": jet["pressure_bar"],
                      "jet_length_m": jet["jet_length_m"]}}


def _g2_cert(sc, v, route, model, parts):
    n = int(v["n_nodes"])
    certs = [_cert("n_nodes", (n // 2, n, 2 * n), lambda k: _g2_answer(sc, v, route, model, n_nodes=k)["value"], 0.02, known={n: parts["value"]})]
    if route == "focused-jet":                    # the lines across the jet doubled
        nr = int(parts["provenance"]["n_r"])
        certs.append(_cert("n_r", (nr, 2 * nr), lambda k: _g2_answer(sc, v, route, model, n_r=k)["value"], 0.02, known={nr: parts["value"]}))
    return tuple(certs), ()


# ------------------------------------------------------------------------------------------------- attosecond metrology
def _jitter_answer(sc, v, route, model, n_shots=None):
    from ..atto_interferometry.attosecond_trains import train_statistics
    orders = list(range(int(v["lowest_order"]), int(v["highest_order"]) + 1, 2))
    r = train_statistics(None, orders, sc.driver.mean_intensity_wcm2, sc.target.ionization_potential, sc.driver.omega_au, n_modes=_n_modes(sc),
                         n_shots=int(n_shots or v["n_shots"]))
    return {"value": r["timing_std"] * 24.188843, "extra": {"timing_mean_as": r["timing_mean"] * 24.188843, "fwhm_mean_as": r["fwhm_mean"] * 24.188843,
                                                            "fwhm_std_as": r["fwhm_std"] * 24.188843, "probability_empty": r["probability_empty"]}}


def _jitter_cert(sc, v, route, model, parts):
    n = int(v["n_shots"])
    return (_cert("n_shots", (n, 2 * n), lambda k: _jitter_answer(sc, v, route, model, n_shots=k)["value"], 2.0, known={n: parts["value"]}),), ()


def _rabbitt_answer(sc, v, route, model):
    from ..atto_interferometry.quantum_dressing import dressing_moments, quantum_dressing_rabbitt
    n = float(v["mean_photons"])
    if v["dressing"] == "coherent":
        mom = dressing_moments("coherent", alpha=np.sqrt(n))
    elif v["dressing"] == "thermal":
        mom = dressing_moments("thermal", n=n)
    else:
        mom = dressing_moments("squeezed_vacuum", r=float(np.arcsinh(np.sqrt(n))), theta=float(v["squeeze_angle"]))
    r = quantum_dressing_rabbitt(mom, np.linspace(0, 2 * np.pi / sc.driver.omega_au, 64), sc.driver.omega_au, M_a=1.0, M_e=float(v["pathway_ratio"]))
    return {"value": r["visibility"], "extra": {"phase": r["phase"], "mean_signal": r["mean"]}}


_ATOM = ("atom/sfa",)
DIRECTION_QUESTIONS = [
    register_question(Question(
        name="conditional_driver", direction="driver_back_action",
        summary="the driver's photon number given a click on a harmonic, in units of its mean (joint driver-harmonic mixture)",
        answer=_driver_answer, certify=_driver_cert, routes=("joint-mixture",), models=_ATOM,
        requires=(requirement("photon number", lambda sc: sc.condition("photons_per_pulse") is not None, "state photons_per_pulse"),),
        inputs={"order": Param(int, 19, bounds=(3, None)), "detected_photons_at_mean": Param(float, 100.0, bounds=(0.0, None)),
                "detection_efficiency": Param(float, 0.1, bounds=(1e-6, 1.0)), "n_atoms": Param(float, 1e9, bounds=(0.0, None)),
                "n_nodes": Param(int, 1600, bounds=(8, None))},
        evidence=("backaction",), output="E[u|click] (extras: the shift and its paid part, the depletion, the fixed-driver verdict)", units="",
        observes="driver")),
    register_question(Question(
        name="electron_clamp", direction="photoelectrons",
        summary="the electron clamp factor c_e under a quantum driver (orbit model with depletion weights, or depleted SFA shots)",
        answer=_clamp_answer, certify=_clamp_cert, routes=("orbit-model", "sfa-shots"), models=_ATOM,
        inputs={"x": Param(float, 0.35, bounds=(0.05, 2.0)), "measure": Param(str, "half", choices=("half", "reference")),
                "n_nodes": Param(int, 400, bounds=(8, None))},
        evidence=("photoelectrons",), output="c_e at <I> = x I_sat (model)", units="", observes="electron")),
    register_question(Question(
        name="solid_clamp_share", direction="solids",
        summary="the share of the above-gap interband yield carried by shots beyond breakdown under a quantum driver",
        answer=_solid_answer, certify=_solid_cert, routes=("line-ensemble",), models=("material/sbe",),
        inputs={"x": Param(float, 0.2, bounds=(0.01, 2.0)), "n_nodes": Param(int, 12, bounds=(4, None)), "pts_per_cycle": Param(int, 300, bounds=(200, None)),
                "n_k": Param(int, 64, bounds=(16, None)), "max_order": Param(int, 30, bounds=(5, None)),
                "breakdown_field_vpa": Param(float, None, optional=True, bounds=(0.0, None))},
        evidence=("solids",), output="interband share beyond breakdown (extras: total share, ends, breakdown field)", units="")),
    register_question(Question(
        name="two_centre_minimum", direction="molecules",
        summary="the two-centre minimum of an aligned linear molecule from a single short trajectory (3D partial waves)",
        answer=_minimum_answer, certify=_minimum_cert, routes=("single-trajectory",), models=("molecule/tdse3d",),
        inputs={"l_max": Param(int, 40, bounds=(10, None)), "dr": Param(float, 0.05, bounds=(0.005, 0.2)), "r_abs": Param(float, 45.0, bounds=(10.0, None)),
                "width": Param(float, 25.0, bounds=(5.0, None)), "dt": Param(float, 0.025, bounds=(0.001, 0.1))},
        evidence=("molecules", "two_centre_minimum_3d"), output="photon energy of the minimum (a.u.; extras: depth, the k R = pi bracket)",
        units="a.u.")),
    register_question(Question(
        name="noise_induced_even_harmonics", direction="molecules",
        summary="even harmonics of aligned H2+ opened by a weak quantum 2 omega mode (thermal or squeezed vacuum)",
        answer=_even_answer, routes=("half-cycle-response",), models=("molecule/tdse3d",),
        requires=(requirement("H2+ at R = 2", lambda sc: sc.target.species == "H2+" and abs(float(dict(sc.target.params).get("R_bohr", 0)) - 2.0) < 1e-9,
                              "the stored responses are of H2+ at R = 2 bohr"),),
        inputs={"order": Param(int, 30, bounds=(10, 40)), "relative_intensity": Param(float, 1e-4, bounds=(0.0, None)),
                "mode": Param(str, "thermal", choices=("thermal", "squeezed")), "squeeze_angle": Param(float, 0.0),
                "gate": Param(float, 0.95, choices=(0.95, 0.90))},
        evidence=("molecules", "two_colour_even_harmonics"), output="even/odd intensity ratio at the order", units="")),
    register_question(Question(
        name="macroscopic_harmonic_g2", direction="collective",
        summary="g2 of a harmonic from a gas jet under quantum phase matching (focal average, phase matching, plasma)",
        answer=_g2_answer, certify=_g2_cert, routes=("quantum-phase-matching", "focused-jet"), choose_route=_g2_route, models=_ATOM,
        inputs={"harmonic": Param(int, 19, bounds=(3, None)),
                "pressure_bar": Param(float, None, optional=True, bounds=(0.0, None), doc="without a gas jet in the scenario (default 0.1)"),
                "jet_length_mm": Param(float, None, optional=True, bounds=(0.0, None), doc="without a gas jet in the scenario (default 1)"),
                "plasma": Param(str, "peak", choices=("peak", "end", "none"), doc="ionization of the plasma term (focused jet: on or none)"),
                "n_nodes": Param(int, 320, bounds=(8, None)), "n_table": Param(int, 24, bounds=(6, None)),
                "n_r": Param(int, 96, bounds=(8, None), doc="lines across the focused jet"),
                "n_z": Param(int, 32, bounds=(4, None), doc="slices of the focused jet (the phase is integrated within each)")},
        evidence=("collective_emission",), output="macroscopic g2", units="")),
    register_question(Question(
        name="attosecond_timing_jitter", direction="metrology",
        summary="the shot-to-shot timing jitter of the attosecond bursts under a fluctuating driver (short trajectories, flat plateau)",
        answer=_jitter_answer, certify=_jitter_cert, routes=("short-trajectory-train",), models=_ATOM,
        inputs={"lowest_order": Param(int, 13, bounds=(3, None)), "highest_order": Param(int, 25, bounds=(5, None)), "n_shots": Param(int, 384, bounds=(8, None))},
        evidence=("attosecond_trains",), output="standard deviation of the burst timing (as)", units="as")),
    register_question(Question(
        name="rabbitt_dressing_visibility", direction="metrology",
        summary="the RABBITT sideband visibility with a quantized dressing field (coherent, thermal or squeezed vacuum)",
        answer=_rabbitt_answer, routes=("second-order",),
        inputs={"dressing": Param(str, "squeezed_vacuum", choices=("coherent", "thermal", "squeezed_vacuum")), "mean_photons": Param(float, 1.0, bounds=(0.0, None)),
                "squeeze_angle": Param(float, 0.0), "pathway_ratio": Param(float, 1.0, bounds=(0.0, None))},
        evidence=("attosecond_trains",), output="sideband visibility", units="", observes="electron")),
]


# --------------------------------------------------------------------------------------------------------------- routes
_GAMMA = ("bsv", "thermal")
_UP = lambda sc: sc.driver.ponderomotive_au                                          # noqa: E731


def _orbit_vs_sfa(sc, v, parts):
    """The level of c_e from depleted SFA shots against the orbit model on the same nodes and shots (docs/sfa_electron_clamp.py,
    record photoelectrons): stored for single-mode hydrogen (exact rates), four-mode hydrogen (ADK) and single-mode argon
    (ppt_p) at 800 nm, 8 cycles; other configurations are not assessed."""
    import json
    from pathlib import Path
    M = intensity_law_modes(sc)
    key = {("H", 1.0): "sfa_H_M1_refined.json", ("H", 4.0): "sfa_M4_refined.json", ("Ar", 1.0): "sfa_Ar_M1_refined.json"}.get((sc.target.species, M))
    if key is None or abs(sc.driver.wavelength - 800.0) > 10.0 or abs(sc.driver.n_cycles - 8.0) > 0.5:
        return None
    d = json.loads((Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "electron_clamp" / key).read_text())
    dev = d["level"]["refined"] / d["orbit_level_same_quadrature"]["refined"] - 1.0
    return (float(dev), 0.06, abs(dev) <= 0.06)


def _rising_single_shots(sc, v, parts):
    n = int((parts.get("provenance") or {}).get("single_shots", 9))
    k = int(parts["extra"]["rising_single_shots"])
    return (k, n, k == n)


def _fixed_driver(sc, v, parts):
    f = float(parts["extra"]["depletion_fraction"])
    return (f, 0.01, f < 0.01)


def _zone_average_tested(sc, v, parts):
    return (sc.target.species, "ZnO:Gamma-M or ZnO:Gamma-A (the photoelectron and bunching runs of 2026-10-10)", sc.target.species in ("ZnO:Gamma-M", "ZnO:Gamma-A"))


def _stored_h2plus_driver(sc, v, parts):
    w780 = 45.5634 / 780.0
    dw = abs(sc.driver.omega_au / w780 - 1.0)
    dI = abs(sc.driver.mean_intensity_wcm2 / 2e14 - 1.0)
    return (f"{sc.driver.wavelength:.0f} nm, {sc.driver.mean_intensity_wcm2:.3g} W/cm^2", "780 nm, 2e14 W/cm^2 (within 2 % and 10 %)",
            dw <= 0.02 and dI <= 0.10)


def _coherent_pump(sc, v, parts):
    return (sc.driver.kind, "coherent", sc.driver.kind == "coherent")


def _thin_target(sc, v, parts):
    if sc.medium is None or sc.medium.kind != "gas_jet":
        return None
    geo = sc.medium.si(sc.driver)
    r = geo["jet_length_m"] / geo["z_R_m"]
    return (float(r), 0.1, r <= 0.1)


def _inside_grid(sc, v, parts):
    p = float(parts["extra"]["probability_clipped"])
    return (p, 1e-3, p <= 1e-3)


def _plateau_orders(sc, v, parts):
    nc = (sc.target.ionization_potential + 3.17 * _UP(sc)) / sc.driver.omega_au
    return (int(v["highest_order"]), float(nc), int(v["highest_order"]) < nc)


def _electron_end_photons(sc, v, parts):
    return (10.0 * _UP(sc) + sc.target.ionization_potential) / sc.driver.omega_au


_ONE_COLOUR = ("coherent", "bsv", "thermal", "amplitude_squeezed", "phase_squeezed")
register_question_route(QuestionRoute(
    "joint-mixture", "the joint driver-harmonic mixture over the driver's photon-number law (qhhg.backaction_mixture)",
    drivers=("coherent",) + _GAMMA, photon_order=lambda sc, v, parts: abs(float(parts["extra"]["local_yield_exponent"])),
    conditions=(("fixed driver (depletion < 1 %)", _fixed_driver, "marginal"),),
    assumptions=("the harmonic's click is a photon-number measurement of a mixture of coherent harmonic states",),
    checks=("backaction",)))
register_question_route(QuestionRoute(
    "orbit-model", "the classical return orbits of the plateau end with depletion weights (strong_field.electron_clamp)",
    drivers=("coherent",) + _GAMMA, photon_order=_electron_end_photons,
    conditions=(("orbit model against the depleted SFA on the same shots (within the 6 % model term)", _orbit_vs_sfa, "marginal"),),
    checks=("photoelectrons", "photoelectron_plateau_3d")))
register_question_route(QuestionRoute(
    "sfa-shots", "depleted SFA shots over the Gamma law, inverted through refined single shots (strong_field.electron_clamp)",
    drivers=_GAMMA, photon_order=_electron_end_photons,
    conditions=(("single-shot ends rise with the intensity (no jumps between the plateau and its shoulders)", _rising_single_shots, "marginal"),),
    checks=("photoelectrons", "photoelectron_plateau_3d")))
register_question_route(QuestionRoute(
    "line-ensemble", "the Bloch equations on one line of the zone (k_perp = 0) over the Gamma law (solids.clamp.bsv_ensemble)",
    drivers=_GAMMA, photon_order=lambda sc, v, parts: float(v["max_order"]),
    conditions=(("zone average tested against the line", _zone_average_tested, "marginal"),),
    assumptions=("one transverse line overstates the excitation; for ZnO the zone average keeps the shares within 0.02 "
                 "(record solid_zone_average)",), checks=("solids", "solid_zone_average")))
register_question_route(QuestionRoute(
    "single-trajectory", "one short trajectory at the mean intensity in the 3D partial-wave solver (tdse3d.molecular_spectra)",
    drivers=_ONE_COLOUR, average="mean-field",
    assumptions=("the minimum's position is a property of the recombination dipole (k R = pi): the driver's fluctuations change its "
                 "depth, not its position",), checks=("molecules", "two_centre_minimum_3d")))
register_question_route(QuestionRoute(
    "half-cycle-response", "stored half-cycle responses of aligned H2+ and the moments of a weak quantum 2 omega mode",
    drivers=_ONE_COLOUR, average="moments",
    conditions=(("driver of the stored responses", _stored_h2plus_driver, "invalid"),
                ("coherent pump (the stored responses are of the mean pump)", _coherent_pump, "marginal")),
    assumptions=("first order in the weak quantum mode",), checks=("molecules", "two_colour_even_harmonics")))
register_question_route(QuestionRoute(
    "quantum-phase-matching", "a thin target at focus: the focal average of the single-atom yield and the 1D phase matching of each "
    "shot's plasma (propagation.quantum_phase_matching)", drivers=_GAMMA, photon_order=lambda sc, v, parts: float(v["harmonic"]),
    conditions=(("thin target (jet length below 0.1 z_R)", _thin_target, "marginal"),
                ("shots inside the single-atom grid (probability beyond its top)", _inside_grid, "marginal")),
    assumptions=("the driver is not reshaped by the medium (no Kerr, defocusing or losses)",), checks=("collective_emission",)))
register_question_route(QuestionRoute(
    "focused-jet", "a gas jet of finite length anywhere in a Gaussian focus: straight lines with the longitudinal intensity, the "
    "Gouy and dipole phases, plasma and absorption of each shot (macroscopic_bsv.focused_spectrum), tabulated over the shots "
    "(propagation.quantum_phase_matching.focused_jet_statistics)", drivers=_GAMMA, photon_order=lambda sc, v, parts: float(v["harmonic"]),
    conditions=(("shots inside the single-atom grid (probability beyond its top)", _inside_grid, "marginal"),),
    assumptions=("the driver is not reshaped by the medium (the analytic focus)",
                 "no diffraction of the harmonic: lines add in intensity (paraxial, a medium up to about 2 z_R)"),
    checks=("collective_emission", "propagation_closed_forms")))
register_question_route(QuestionRoute(
    "short-trajectory-train", "classical short-branch emission times of each shot over the Gamma law (atto_interferometry)",
    drivers=_GAMMA, photon_order=lambda sc, v, parts: float(v["highest_order"]),
    conditions=(("orders below the mean field's cutoff", _plateau_orders, "marginal"),),
    assumptions=("a flat plateau; no macroscopic attochirp compensation",), checks=("attosecond_trains",)))
register_question_route(QuestionRoute(
    "second-order", "two-photon (one dressing photon) RABBITT pathways, exact in the dressing state's moments at that order",
    average="moments", checks=("attosecond_trains",)))

