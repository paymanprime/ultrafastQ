# SPDX-License-Identifier: MIT
"""Records of the SFA-level engines.

* ``engines_uniform``  -- the shared saddle machinery and the uniform asymptotics of the quantum orbits: the
  Airy integral, Berry's Stokes multiplier, the complex cutoff against Lewenstein's law, cell uniform-sfa-cutoff (the uniform pair
  against the grid lines through the cutoff), the uniform tail against the orbit model's Airy tail, and the re-score
  of the orbit cells with uniform tails.
* ``engines_continuum``  -- continuum states on the FE-DVR grid and quantitative rescattering: Coulomb waves,
  Stobbe's cross-section, the length and acceleration forms, Seaton's theorem, argon's Cooper minimum, cell qrs-sfa-identity (the
  plane-wave identity and hydrogen against coulomb_sfa), and the photoelectron plateau of the photoelectron and bunching runs re-scored with
  the exact backscattering cross-section (a limit of validity: the factor does not close the gap).
* ``engines_numerics``  -- the Krylov defect bound, the orders of the Magnus schemes, step-doubling control,
  the split operator's step error in the 1D atom, iSURF on the irECS grid against first-order perturbation theory, and
  the window operator.
* ``engines_source``  -- the driven atom as an emission source: the field-free kernel, Hermiticity and positivity,
  a physical Gaussian state, and cell atomic-source-qed-fock (the kernel against the exact two-mode QED wavefunction at weak coupling).
* ``engines_fano``  -- continuum and autoionization in the transient-absorption kernel: the 2.19.0 kernel without
  them, the Fano line with its q, the oscillator-strength sum, the continuum pseudo-states and the 1.2 fs beat.

Registered with the method records (``benchmarks.records_methods`` calls :func:`register`).  Every check is computed
in the run with reduced grids (about a minute and a half in all), except the re-score of the orbit cells, which reads
docs/data/clamp_theory.json through the shipped engine_cells_sfa.json (four minutes of orbit-model runs).
"""
from __future__ import annotations

import json
import os
from pathlib import Path as _Path

import numpy as np

from .datasets import BenchmarkDataset, _register
from .validation import ValidationResult

__all__ = ["register", "ENGINES_META"]

AU_EV = 27.211386245988
AU_FS = 0.02418884326585747

_COMMON = dict(year=2026, doi="", quantities={})
_register(BenchmarkDataset(
    key="engines_uniform", library_record=True,
    paper="ultrafastq: the saddle machinery and the uniform asymptotics of the quantum orbits",
    reference="semiclassical.saddles, semiclassical.uniform; Figueira de Morisson Faria et al., PRA 66, 043413 (2002); "
              "Pisanty et al., J. Phys. Photonics 2, 034013 (2020)",
    platform="closed forms (the Airy integral, the Stokes switch of Ai), the complex cutoff, and the uniform pair against the grid "
             "lines of the periodic Lewenstein model (Kr, 1600 nm, 1e14 W/cm^2), computed in the run",
    missing_for_quantitative=["none: closed forms and the library's own grid model"], **_COMMON))
_register(BenchmarkDataset(
    key="engines_continuum", library_record=True,
    paper="ultrafastq: continuum states on the FE-DVR grid and quantitative rescattering",
    reference="tdse3d.continuum, semiclassical.qrs; Le et al., PRA 80, 013401 (2009); Morishita et al., PRL 100, 013903 (2008)",
    platform="scattering states of hydrogen and the Tong-Lin argon potential, Stobbe's cross-section, Seaton's theorem, the "
             "recombination factor against the Coulomb-corrected SFA, and the back-rescattered plateau of argon (the photoelectron and bunching runs of 2026-10-10)",
    missing_for_quantitative=["3D TDSE harmonic amplitudes and phases of He and Ar for the QRS cell (the QRS, SCID and GPU runs)"],
    **_COMMON))
_register(BenchmarkDataset(
    key="engines_numerics", library_record=True,
    paper="ultrafastq: shared propagators and the photoelectron flux on the irECS grid",
    reference="numerics.propagators, tdse3d.flux; Blanes and Moan, Appl. Numer. Math. 56, 1519 (2006); Jawecki et al., BIT 60, "
              "157 (2020); Morales, Bredtmann and Patchkovskii, J. Phys. B 49, 245001 (2016)",
    platform="driven few-level systems against fine references, the 1D atom against CFM6, and hydrogen (potential cut at 14 a.u.) "
             "in a weak XUV pulse on the irECS grid against first-order perturbation theory",
    missing_for_quantitative=["GPU timings of the engine harness (the QRS, SCID and GPU runs)"], **_COMMON))
_register(BenchmarkDataset(
    key="engines_source", library_record=True,
    paper="ultrafastq: the driven atom as an emission source (connected two-time dipole kernel)",
    reference="sources.atomic; Stammer et al., PRX Quantum 5, 010316 (2024); qedhhg.HarmonicModeQED (de-la-Pena et al., "
              "arXiv:2512.03987)",
    platform="the 1D atom of the library and the neon model atom of the QED references, the kernel against the exact "
             "electron-plus-two-modes wavefunction at weak cavity coupling",
    missing_for_quantitative=["the 3D atom's kernel (the batched 3D propagation of many states, then cluster runs)"], **_COMMON))
_register(BenchmarkDataset(
    key="engines_fano", library_record=True,
    paper="ultrafastq: continuum and autoionizing states in the transient-absorption kernel of helium",
    reference="atto_interferometry.fano; Domke et al., PRA 53, 1424 (1996); Ott et al., Science 340, 716 (2013) and Nature 516, "
              "374 (2014)",
    platform="the bound singlets with continuum pseudo-states, the direct-ionization background and the "
             "sp2+ and sp3+ resonances (Domke's energies, widths and q)",
    missing_for_quantitative=["measured transient-absorption spectra of the doubly excited states with their delays",
                              "inter-state dipoles of the dark doubly excited states (the beat uses a model coupling)"], **_COMMON))


def _cells_data() -> dict:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "engine_cells_sfa.json")
    return json.loads(_Path(path).read_text()) if os.path.exists(path) else {}


# -------------------------------------------------------------------------------------------------
def _uniform_validator() -> list:
    from scipy.special import airy

    from ..semiclassical.saddles import continuous_sign, stokes_multiplier, uniform_pair
    from ..semiclassical.uniform import UnitDipole, complex_cutoff, uniform_spectrum, uniform_vs_grid
    key, out = "engines_uniform", []
    a = 0.3
    state, r_p, r_m, worst = None, None, None, 0.0
    for x in np.linspace(8.0, -4.0, 601) + 0.05j:
        up = np.sqrt(x)
        um = -up
        r_p = continuous_sign(np.sqrt(2 * np.pi / (-2j * up)), r_p)
        r_m = continuous_sign(np.sqrt(2 * np.pi / (-2j * um)), r_m)
        val, state = uniform_pair((1 + a * up) * r_p, (1 + a * um) * r_m, up**3 / 3 - x * up, um**3 / 3 - x * um, state)
        ai, aip, _, _ = airy(-x)
        exact = 2 * np.pi * (ai - 1j * a * aip)
        worst = max(worst, abs(val - exact) / max(abs(exact), 1e-3))
    out.append(ValidationResult(key, "uniform_pair_is_exact_for_the_airy_integral", bool(worst < 1e-10), worst,
                                "the uniform pair built from the two stationary-phase terms equals int (1 + a u) exp(i(u^3/3 - x u)) du "
                                "within 1e-10 from x = 8 through the coalescence to x = -4",
                                detail=f"worst relative error {worst:.1e}; the branches are fixed at x = 8, where the stationary-phase "
                                       f"pair differs by {state['match']:.1e}"))
    th = np.linspace(0.0, np.pi, 181)
    z = 6.0 * np.exp(1j * th)
    xi = (2.0 / 3.0) * z**1.5
    pref = z ** (-0.25) / (2 * np.sqrt(np.pi))
    scale = np.abs(pref * np.exp(-xi)) + np.abs(pref * np.exp(xi)) * (th > 2 * np.pi / 3)
    err_s = float(np.max(np.abs(pref * (np.exp(-xi) + 1j * stokes_multiplier(-2 * xi) * np.exp(xi)) - airy(z)[0]) / scale))
    err_n = float(np.abs(pref * np.exp(-xi) - airy(z)[0])[-1] / scale[-1])
    out.append(ValidationResult(key, "stokes_multiplier_switches_the_subdominant_term", bool(err_s < 0.012 and err_n > 0.3), err_s,
                                "Ai(z) on |z| = 6 with Berry's multiplier: within 1.2 % of the dominant term at every angle, where "
                                "dropping the subdominant term fails by more than 30 % on the negative axis",
                                detail=f"worst {100 * err_s:.2f} % with the multiplier; {100 * err_n:.0f} % without it at arg z = pi"))
    w, Ip = 0.057, 0.5
    F = [float(complex_cutoff(np.sqrt(4 * w * w * Ip / r), w, Ip)["F"]) for r in (0.05, 0.5, 2.0)]
    ok = bool(1.31 < F[0] < 1.335 and F[0] > F[1] > F[2] > 1.2)
    out.append(ValidationResult(key, "complex_cutoff_follows_lewenstein", ok, F[0],
                                "the coalescence of the short and long saddles lies at Re Omega_c = I_p F(I_p/U_p) + 3.17 U_p with "
                                "F -> 1.32 as I_p/U_p -> 0, falling with I_p/U_p (Lewenstein et al. 1994)",
                                detail="F = " + ", ".join(f"{v:.4f}" for v in F) + " at I_p/U_p = 0.05, 0.5, 2"))
    r = uniform_vs_grid(np.sqrt(1e14 / 3.50944758e16), 1239.84193 / 1600 / AU_EV, 0.5145)
    u, s = r["uniform"], r["spa"]
    ok = bool(u["window"]["rms"] < 0.15 and u["cutoff"]["max"] < 0.2 and s["cutoff"]["max"] > 1.0)
    out.append(ValidationResult(key, "uniform_lines_follow_the_grid_through_the_cutoff", ok, float(u["window"]["rms"]),
                                "cell uniform-sfa-cutoff: the uniform pair reproduces the grid lines of the same periodic model within 15 % rms (complex "
                                "deviation over the local amplitude) from 1.8 U_p to 30 dB below the plateau; the stationary-phase pair "
                                "fails at the cutoff",
                                detail=f"Kr, 1600 nm, 1e14 W/cm^2 (U_p/omega = {r['Up_over_omega']:.1f}): uniform rms {u['window']['rms']:.3f} "
                                       f"(max {u['window']['max']:.3f}, {u['window']['n']} lines), beyond the cutoff max {u['cutoff']['max']:.3f}; "
                                       f"stationary phase rms {s['window']['rms']:.1f}, beyond the cutoff max {s['cutoff']['max']:.0f}"))
    w16 = 1239.84193 / 1600 / AU_EV
    Up = 240.0 * w16
    from ..semiclassical.clamp_theory import return_curve
    rc = return_curve()
    N = (1.32 * 0.5 + rc["E_max_over_Up"] * Up) / w16
    dq = (rc["c1"] * Up * w16 * w16 / 2.0) ** (1.0 / 3.0) / w16
    q = np.arange(N - 8 * dq, N + 6 * dq, 0.1)
    us = uniform_spectrum(np.sqrt(4 * w16 * w16 * Up), w16, UnitDipole(0.5), q)
    x = (q - N) / dq
    ref = (x >= -6) & (x <= -3)
    g = np.minimum(np.maximum.accumulate((np.abs(us["uniform"]) / np.median(np.abs(us["short"][ref])))[::-1])[::-1], 1.0)
    x25 = float(x[np.nonzero(20 * np.log10(np.maximum(g, 1e-300)) >= -25)[0][-1]])
    model = float((1.5 * 25 * np.log(10.0) / 20.0) ** (2.0 / 3.0))
    out.append(ValidationResult(key, "uniform_tail_is_the_orbit_models_airy_tail_in_the_limit", bool(abs(x25 - model) < 0.1), x25 - model,
                                "at large U_p/omega the uniform pair (without matrix element) falls to -25 dB at the same scaled "
                                "distance beyond N as the orbit model's Airy tail, within 0.1 dq",
                                detail=f"hydrogen, 1600 nm, U_p/omega = 240: x(-25 dB) = {x25:.3f} against {model:.3f}"))
    d = _cells_data().get("uniform", {}).get("orbit_rescore")
    if d:
        ch = d["change_against_airy"]
        su, sa = d["summary_uniform"], d["summary_airy"]
        ok = bool(abs(ch["peak_envelope"]["mean_ratio"] - 1) < 0.02 and abs(ch["comb"]["mean_ratio"] - 1) < 0.02
                  and su["peak_envelope"]["8_cycles"]["rms"] > 0.05)
        out.append(ValidationResult(key, "orbit_cells_rescored_with_uniform_tails", ok, float(ch["peak_envelope"]["mean_ratio"] - 1),
                                    "re-score of the orbit cells: uniform tails change the orbit model's c by less than 2 % on average, so "
                                    "the 8-cycle deficit is not a cutoff-shape effect and the cells keep their verdicts",
                                    detail=f"c with uniform over Airy tails: peak envelope {ch['peak_envelope']['mean_ratio']:.4f} "
                                           f"({ch['peak_envelope']['min_ratio']:.3f}-{ch['peak_envelope']['max_ratio']:.3f}), comb "
                                           f"{ch['comb']['mean_ratio']:.4f}; rms against the native 3D TDSE runs at 8 cycles: peak envelope "
                                           f"{su['peak_envelope']['8_cycles']['rms']:.3f} (Airy {sa['peak_envelope']['8_cycles']['rms']:.3f}), "
                                           f"dense median {su['comb_median']['8_cycles']['rms']:.3f} (Airy {sa['comb_median']['8_cycles']['rms']:.3f}); "
                                           f"16-32 cycles peak envelope {su['peak_envelope']['16_32_cycles']['rms']:.3f}"))
    return out


# ---------------------------------------------------------------------------------------------------
def _continuum_validator() -> list:
    from ..semiclassical.coulomb_sfa import photoionization_cross_sections, recombination_correction
    from ..semiclassical.qrs import plateau_factor, qrs_factor
    from ..semiclassical.saddlepoint import Hydrogenic1s
    from ..tdse3d.continuum import (
        continuum_grid,
        coulomb_phase,
        phase_shifts,
        photoionization_cross_section,
        quantum_defects,
        recombination_dipole,
        scattering_state,
    )
    from ..tdse3d.potentials import Coulomb, CustomPotential, TongLin
    key, out = "engines_continuum", []
    H, Ar = Coulomb(1.0), TongLin("Ar")
    free = CustomPotential(lambda r: 0 * r, lambda r: 0 * r, z_origin=0.0, name="free")
    g = continuum_grid(H, [0.05, 1.0], lmax=3)
    dmax = max(abs(scattering_state(H, e, l, grid=g).delta) for e in (0.05, 1.0) for l in (0, 1, 3))
    out.append(ValidationResult(key, "coulomb_waves_have_no_short_range_phase", bool(dmax < 1e-8), dmax,
                                "the scattering states of -1/r matched to Coulomb functions have short-range phases below 1e-8",
                                detail=f"E = 0.05 and 1 a.u., l = 0, 1, 3: max |delta| {dmax:.1e}"))
    w = np.array([0.6, 1.0, 2.0])
    k = np.sqrt(2 * (w - 0.5))
    pi = photoionization_cross_section(H, 1, 0, w)
    pa = photoionization_cross_section(H, 1, 0, w, form="acceleration")
    e1 = float(np.max(np.abs(pi["sigma"] / photoionization_cross_sections(k)["exact"] - 1)))
    e2 = float(np.max(np.abs(pa["sigma"] / pi["sigma"] - 1)))
    pw = recombination_dipole(H, 1, 0, w - 0.5, plane_wave=True)["d"]
    e3 = float(np.max(np.abs(pw / Hydrogenic1s(0.5).dipole(k) - 1)))
    out.append(ValidationResult(key, "stobbe_cross_section_of_hydrogen", bool(e1 < 1e-8), e1,
                                "the 1s photoionization cross-section from the FE-DVR continuum equals Stobbe's closed form within 1e-8",
                                detail=f"photon energies 0.6-2 a.u.: {e1:.1e}"))
    out.append(ValidationResult(key, "length_and_acceleration_forms_agree", bool(e2 < 1e-8 and e3 < 1e-10), e2,
                                "the length and acceleration forms of the dipole agree within 1e-8 (exact eigenstates of one "
                                "discretized Hamiltonian), and the plane-wave dipole on the quadrature is the library's hydrogenic one",
                                detail=f"forms {e2:.1e}; plane-wave dipole against Hydrogenic1s.dipole {e3:.1e}"))
    qd = quantum_defects(Ar, 1, 12)
    mu0 = float(np.polyfit(qd["energies"][-6:], qd["mu_mod_1"][-6:], 2)[-1])
    Es = np.array([0.001, 0.002, 0.004, 0.006, 0.01])
    d0 = float(np.mod(np.polyfit(Es, phase_shifts(Ar, Es, 1) / np.pi, 2)[-1], 1.0))
    diff = float((mu0 - d0 + 0.5) % 1 - 0.5)
    out.append(ValidationResult(key, "seaton_threshold_phase_equals_the_quantum_defect", bool(abs(diff) < 1e-4), diff,
                                "Seaton's theorem: the p-wave phase of argon at threshold equals pi times the limit of the Rydberg "
                                "quantum defects (modulo pi) within 1e-4",
                                detail=f"mu(E -> 0-) = {mu0:.6f} from the bound np series, delta(0+)/pi = {d0:.6f} mod 1"))
    wc = np.linspace(30.0, 50.0, 41) / AU_EV
    pc = photoionization_cross_section(Ar, 3, 1, wc)
    R2 = pc["R"][2]
    s = np.nonzero(np.diff(np.sign(R2)))[0]
    zc = float((wc[s[0]] - R2[s[0]] * (wc[s[0] + 1] - wc[s[0]]) / (R2[s[0] + 1] - R2[s[0]])) * AU_EV) if s.size == 1 else float("nan")
    out.append(ValidationResult(key, "argon_cooper_minimum", bool(s.size == 1 and 37.5 < zc < 39.0), zc,
                                "the d-wave dipole of argon's 3p (Tong-Lin) changes sign once between 30 and 50 eV photon energy, "
                                "at 38.2 eV in this potential (experiment: about 48 eV in photoionization, 51-53 eV in harmonics)",
                                detail=f"zero at {zc:.2f} eV; the subshell cross-section is smallest at {wc[np.argmin(pc['sigma'])] * AU_EV:.1f} eV"))
    q = np.arange(11.0, 41.0, 4.0)
    fi = qrs_factor(Ar, 3, 1, q, 0.057, Ip=0.5792, sfa_dipole="plane_wave", continuum_potential=free)
    ident = float(np.max(np.abs(fi["C"] - 1)))
    out.append(ValidationResult(key, "qrs_identity_with_plane_waves", bool(fi["above"].all() and ident < 1e-7), ident,
                                "cell qrs-sfa-identity: with the continuum of no interaction (FE-DVR scattering states matched to Riccati-Bessel "
                                "functions) and the plane-wave dipole, quantitative rescattering returns the SFA within 1e-7",
                                detail=f"argon 3p, H11-H39 at 800 nm: max |C - 1| = {ident:.1e}"))
    fh = qrs_factor(H, 1, 0, q, 0.057, Ip=0.5)
    eh = float(np.max(np.abs(np.abs(fh["C"]) ** 2 / recombination_correction(q, 0.057, 0.5) - 1)))
    kk = np.sqrt(2 * (q * 0.057 - 0.5))
    ph = np.angle(fh["C"] * np.exp(-1j * coulomb_phase(1, -1 / kk)))
    ep = float(np.max(np.minimum(np.abs(ph), np.abs(np.abs(ph) - np.pi))))
    out.append(ValidationResult(key, "qrs_hydrogen_equals_coulomb_sfa", bool(eh < 1e-7 and ep < 1e-8), eh,
                                "cell qrs-sfa-identity for hydrogen: |C|^2 is the factor of semiclassical.coulomb_sfa (Stobbe over the plane-wave "
                                "length form) within 1e-7, and the phase of C is the Coulomb phase of the p wave: the sfa-coulomb-3d-peaks "
                                "cell re-scored with QRS is unchanged",
                                detail=f"H11-H39 at 800 nm: |C|^2 against coulomb_sfa {eh:.1e}; phase against sigma_1 {ep:.1e} rad"))
    r8 = json.loads(_Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "long_runs/2026-10-10_bunching_photoelectrons.json")).read_text())["r8_2"]
    ratios, facs = [], []
    for k2 in ("x0.35_length_dt1", "x0.5_length_dt1", "x0.7_length_dt1"):
        run = r8["runs"][k2]
        pf = plateau_factor(Ar, run["Up"], 0.5792, float(np.sqrt(run["intensity"] / 3.50944758e16)))
        facs.append(pf["factor"])
        ratios.append(r8["plateau_height_3d_over_sfa_tonglin"][k2] / pf["factor"])
    worst = max(abs(np.log10(x)) for x in ratios)
    out.append(ValidationResult(key, "qrs_photoelectron_plateau_within_a_factor_3_of_3d", bool(worst <= np.log10(3.0)), float(worst),
                                "the back-rescattered plateau of argon (the photoelectron and bunching runs of 2026-10-10) re-scored with QRS: the SFA's plateau "
                                "times the exact backscattering cross-section of the Tong-Lin potential over its first-Born one lies "
                                "within a factor 3 of the 3D TDSE (the tolerance of cell sfa-3d-photoelectron-plateau)",
                                detail="QRS factors " + ", ".join(f"{f:.2f}" for f in facs) + " at 0.35, 0.5 and 0.7 x 4.25e14 W/cm^2 "
                                       "(return energies of the 4-8 U_p window, tunnelling-weighted); 3D over the corrected SFA "
                                       + ", ".join(f"{x:.1f}" for x in ratios) + ": the exact cross-section does not close the gap "
                                       "(the Born one is too large at the lower return energies), which points to the returning "
                                       "wave packet (Coulomb focusing) or the direct yield of the denominator"))
    return out


# ---------------------------------------------------------------------------------------------------
def _numerics_validator() -> list:
    from scipy.linalg import expm

    from ..numerics.propagators import FieldHamiltonian, adaptive_propagate, convergence_order, lanczos_expm, propagate
    key, out = "engines_numerics", []
    rng = np.random.default_rng(7)
    A = rng.standard_normal((40, 40))
    A = (A + A.T) / 2
    v = rng.standard_normal(40) + 1j * rng.standard_normal(40)
    worst = 0.0
    for tau in (0.2, 1.0, 4.0):
        wv, bound, _ = lanczos_expm(lambda x: A @ x, v, tau, tol=1e-11)
        err = float(np.linalg.norm(wv - expm(-1j * tau * A) @ v))
        worst = max(worst, err - bound - 1e-12 * np.linalg.norm(v))
    out.append(ValidationResult(key, "krylov_defect_bound_holds", bool(worst <= 0), worst,
                                "the defect-based bound of the Lanczos exponential is never below the true error (round-off aside)",
                                detail="random 40 x 40 symmetric matrices, tau = 0.2, 1, 4"))
    H0 = np.diag(np.linspace(-1, 1, 8))
    X = rng.standard_normal((8, 8))
    X = (X + X.T) / 2
    H = FieldHamiltonian(lambda x: H0 @ x, (lambda x: X @ x,), (lambda t: 0.8 * np.cos(1.3 * t),))
    psi0 = np.zeros(8, complex)
    psi0[0] = 1
    orders = {s: float(convergence_order(H, psi0, 0.0, 6.0, s, [20, 40, 80])["orders"][-1]) for s in ("midpoint", "cfm4", "cfm6")}
    ok = all(abs(orders[s] - p) < 0.25 for s, p in (("midpoint", 2), ("cfm4", 4), ("cfm6", 6)))
    out.append(ValidationResult(key, "magnus_schemes_have_their_orders", ok, orders["cfm4"],
                                "the exponential midpoint, CFM4 and its triple jump converge with orders 2, 4 and 6",
                                detail=", ".join(f"{s} {p:.2f}" for s, p in orders.items())))
    ref = propagate(H, psi0, np.linspace(0, 6, 1201), "cfm6", tol=1e-14)["psi"]
    ad = adaptive_propagate(H, psi0, 0.0, 6.0, tol=1e-9)
    e_ad = float(np.linalg.norm(ad["psi"] - ref))
    out.append(ValidationResult(key, "adaptive_steps_meet_the_tolerance", bool(e_ad < 1e-9), e_ad,
                                "step doubling with CFM4 meets the requested tolerance 1e-9",
                                detail=f"error {e_ad:.1e} in {ad['steps'].size} steps ({ad['rejected']} rejected)"))
    from scipy.sparse.linalg import LinearOperator, eigsh

    from ..media.tdse1d import TDSEAtom1D
    w, E0 = 0.114, np.sqrt(2e14 / 3.50944758e16)
    t = np.linspace(0, 2 * np.pi / w, 101)
    field = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(w * t)
    at = TDSEAtom1D(x_max=60.0, n_x=512, dt=0.05, mask_fraction=0.0)
    n = at.x.size
    Hop = LinearOperator((n, n), matvec=lambda vv: np.fft.ifft(0.5 * at.k**2 * np.fft.fft(vv)) + at.V * vv, dtype=complex)
    _, vec = eigsh(Hop, k=1, which="SA", tol=1e-13, v0=np.abs(at.psi0))
    g0 = vec[:, 0] / np.sqrt(np.sum(np.abs(vec[:, 0]) ** 2) * at.dx)
    at.psi0 = g0 * np.sign(np.real(g0[n // 2]))
    rr = at.propagate_magnus(field, t, "cfm6", dt=0.05)
    errs = []
    for dt in (0.1, 0.05):
        a2 = TDSEAtom1D(x_max=60.0, n_x=512, dt=dt, mask_fraction=0.0)
        a2.psi0 = at.psi0
        errs.append(float(np.max(np.abs(a2.propagate(field, t, record_flux=False)["dipole"] - rr["dipole"]))))
    c4 = float(np.max(np.abs(at.propagate_magnus(field, t, "cfm4", dt=0.2)["dipole"] - rr["dipole"])))
    ok = bool(3.0 < errs[0] / errs[1] < 5.0 and c4 < 1e-6)
    out.append(ValidationResult(key, "split_operator_error_is_second_order", ok, errs[1],
                                "the 1D atom's split operator converges with order 2 against CFM6, and CFM4 at four times the step "
                                "agrees with CFM6 within 1e-6",
                                detail=f"400 nm, 2e14 W/cm^2, one cycle: dipole error {errs[0]:.2e} (dt 0.1) and {errs[1]:.2e} (dt 0.05); "
                                       f"CFM4 at 0.2 a.u. {c4:.1e}"))
    from ..tdse3d.continuum import FINE_STRUCTURE, photoionization_cross_section
    from ..tdse3d.flux import irecs_surface_run, isurf_spectrum, partial_wave_spectrum, window_spectrum
    from ..tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    from ..tdse3d.potentials import Coulomb, TruncatedPotential
    from ..tdse3d.pulses import VectorPotentialPulse
    from ..tdse3d.tsurff import tsurff_spectrum
    pot = TruncatedPotential(Coulomb(1.0), r_cut=14.0, width=4.0)
    b = list(np.round(np.arange(0, 2.0001, 0.25), 10)) + list(np.arange(3.0, 28.0001, 1.0))
    bs = ECSRadialBasis(np.array(b), 8, R0=22.0, theta=0.3, n_inf=20, alpha=0.6)
    atom = ECSVelocityAtom(pot, basis=bs, l_max=2, m=0, l_init=0, n_bound=1)
    pulse = VectorPotentialPulse(E0=0.003, omega=1.0, n_cycles=6)
    run = irecs_surface_run(atom, pulse, 16.0, dt=0.04, pts_per_cycle=25)
    E = np.linspace(0.35, 0.65, 13)
    iso = isurf_spectrum(atom, run, E, n_theta=16)
    Ip = -float(np.real(atom.E_init))
    sig = photoionization_cross_section(pot, 1, 0, E + Ip)["sigma"]
    tt = np.linspace(0, pulse.tau, 8001)
    Ew = np.array([np.trapezoid(pulse.field(tt) * np.exp(1j * om * tt), tt) for om in E + Ip])
    pt = sig * np.abs(Ew) ** 2 / (4 * np.pi**2 * FINE_STRUCTURE * (E + Ip))
    pk = int(np.argmax(pt))
    rel = float(iso["dPdE"][pk] / pt[pk] - 1)
    alone = float(tsurff_spectrum(run["record"], E, n_theta=16)["dPdE"][pk] / pt[pk])
    pw = partial_wave_spectrum(iso, atom.l_values)
    ok = bool(abs(rel) < 5e-3 and alone < 0.9 and pw["dPdE_l"][pk, 1] / pw["dPdE"][pk] > 0.999)
    out.append(ValidationResult(key, "isurf_gives_first_order_photoionization", ok, rel,
                                "iSURF on the irECS grid (tSURFF to the end of a weak XUV pulse plus the resolvent remainder) equals "
                                "sigma |E(omega)|^2 / (4 pi^2 alpha omega) with the cross-section of the same potential within 0.5 %, "
                                "where the record alone misses the slow electrons; the electrons are p waves",
                                detail=f"hydrogen (potential cut at 14 a.u.), 27 eV, 6 cycles: iSURF over first order - 1 = {rel:.1e}; the "
                                       f"surface record alone gives {alone:.2f} of it at the peak"))
    from ..tdse3d.fedvr import FEDVRGrid, fedvr_bound_states, graded_elements
    gg = FEDVRGrid(graded_elements(60.0), 10)
    Hd = gg.hamiltonian_dense(Coulomb(1.0).V(gg.r)).real
    Eb, vecs = fedvr_bound_states(gg, Coulomb(1.0), 0, k=2, sigma=-1.0)
    ws = window_spectrum(Hd, np.sqrt(0.7) * vecs[0] + np.sqrt(0.3) * vecs[1], Eb, 0.005)
    dev = float(max(abs(ws["P"][0] - 0.7), abs(ws["P"][1] - 0.3)))
    out.append(ValidationResult(key, "window_operator_finds_the_populations", bool(dev < 1e-3), dev,
                                "the window operator of Schafer and Kulander returns the populations 0.7 and 0.3 of 1s and 2s",
                                detail=f"gamma = 0.005 a.u.: deviation {dev:.1e}"))
    return out


# -------------------------------------------------------------------------------------------------------------
def _source_validator() -> list:
    from dataclasses import replace

    from ..media.tdse1d import TDSEAtom1D
    from ..sources import source_from_medium
    from ..sources.atomic import dipole_kernel, gaussian_covariance, grid_atom, tdse_source
    key, out = "engines_source", []
    at = TDSEAtom1D(x_max=40.0, n_x=192, dt=0.05, mask_fraction=0.0)
    A = grid_atom(at)
    n = A.x.size
    Hm = np.fft.ifft(A.kinetic[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0) + np.diag(A.V)
    E, U = np.linalg.eigh(0.5 * (Hm + Hm.conj().T))
    g = U[:, 0] / np.sqrt(A.dx)
    A2 = replace(A, psi0=(g * np.sign(np.real(g[n // 2]))).astype(complex))
    t = np.linspace(0.0, 20.0, 201)
    kd = dipole_kernel(A2, np.zeros_like(t), t, dt=0.0125, stride=4)
    xs = U.conj().T @ (A.x * U[:, 0])
    tau = kd["t"][:, None] - kd["t"][None, :]
    Kex = (np.abs(xs[1:]) ** 2 @ np.exp(-1j * np.outer(E[1:] - E[0], tau.ravel()))).reshape(tau.shape)
    low = np.tril(np.ones_like(tau, bool))
    e0 = float(np.max(np.abs(kd["kernel"][low] - Kex[low])) / np.max(np.abs(Kex)))
    out.append(ValidationResult(key, "field_free_kernel_is_the_sum_over_states", bool(e0 < 2e-5), e0,
                                "the kernel of the unperturbed atom is sum_n |<n|x|0>|^2 exp(-i omega_n0 (t - t')) within 2e-5 of its scale",
                                detail=f"1D atom, 192 points, 20 a.u., Yoshida steps of 0.0125 a.u.: {e0:.1e}"))
    at2 = TDSEAtom1D(x_max=60.0, n_x=256, dt=0.05, mask_fraction=0.2)
    w, E0 = 0.114, np.sqrt(1e14 / 3.50944758e16)
    t2 = np.linspace(0, 2 * 2 * np.pi / w, 221)
    field = E0 * np.sin(np.pi * t2 / t2[-1]) ** 2 * np.cos(w * t2)
    src = source_from_medium("tdse_atomic", at2, field, t2, omega=w, orders=[3, 5], coupling=1e-3, stride=2)
    K = src.kernel
    ev = np.linalg.eigvalsh(K)
    herm = float(np.max(np.abs(K - K.conj().T)))
    ok = bool(herm == 0.0 and ev.min() > -1e-9 * ev.max())
    out.append(ValidationResult(key, "driven_kernel_is_hermitian_and_positive", ok, float(ev.min() / ev.max()),
                                "the kernel of the driven atom (with its absorbing mask) is Hermitian and positive semidefinite",
                                detail=f"400 nm, 1e14 W/cm^2, two cycles, 111 source times: smallest over largest eigenvalue {ev.min() / ev.max():.1e}"))
    nu = gaussian_covariance(src.cumulants().moments())["symplectic_eigenvalues"]
    out.append(ValidationResult(key, "gaussian_state_is_physical", bool(np.all(nu >= 0.5 - 1e-12) and np.any(nu > 0.5 + 1e-9)),
                                float(nu.min() - 0.5),
                                "the Gaussian state of the harmonic modes from the kernel has symplectic eigenvalues at or above 1/2",
                                detail="H3 and H5: nu - 1/2 = " + ", ".join(f"{x - 0.5:.2e}" for x in nu)))
    from ..qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom
    lam = np.sqrt(8 * np.pi / 1e10)
    atom = ModelAtom(ElectronGrid(length=80.0, spacing=0.4), potential="neon", coupling=lam, absorber_width=0.0)
    q = HarmonicModeQED(atom=atom, omega=0.114, orders=(3, 5), intensity_w_cm2=1e14, fock_cutoff=1, dt=0.05, cycles=2.0)
    rdm = q.propagate(order=4)["photon_rdm"]
    m = rdm.shape[0]
    n_qed = np.array([sum(i * np.real(rdm[i, j, i, j]) for i in range(m) for j in range(m)),
                      sum(j * np.real(rdm[i, j, i, j]) for i in range(m) for j in range(m))])
    T = q.duration()
    t3 = np.linspace(0, T, int(round(T / 0.05)) + 1)

    def fld(tt):
        return q.field * float(q.envelope(np.array([tt]))[0]) * np.cos(q.omega * tt)
    s3 = tdse_source(atom, fld, t3, omega=q.omega, orders=list(q.orders), coupling=1.0, stride=4, dt=0.05, envelope=q.envelope(t3))
    mo = s3.cumulants().moments()
    c = q.mode_couplings()
    n_src = c**2 * (np.abs(mo.alpha) ** 2 + np.real(np.diag(mo.normal)))
    dev = float(np.max(np.abs(n_src / n_qed - 1)))
    out.append(ValidationResult(key, "weak_coupling_matches_exact_two_mode_qed", bool(dev < 0.01), dev,
                                "cell atomic-source-qed-fock: at weak coupling the photon numbers of two harmonic modes from the kernel equal those of the "
                                "exact electron-plus-two-modes wavefunction (qedhhg.HarmonicModeQED) within 1 %",
                                detail=f"neon model atom, 400 nm, 1e14 W/cm^2, two cycles, cavity length 1e10 a.u.: H3 {n_src[0] / n_qed[0]:.4f}, "
                                       f"H5 {n_src[1] / n_qed[1]:.4f} of the exact values (photon numbers {n_qed[0]:.2e}, {n_qed[1]:.2e})"))
    return out


# -------------------------------------------------------------------------------------------------------------
def _fano_validator() -> list:
    from scipy.optimize import curve_fit

    from ..atto_interferometry.fano import (
        DOMKE_1996,
        DOMKE_1996_SOURCE,
        FanoHelium,
        FanoResonance,
        absorption_cross_section,
        dressed_kernel_fano,
        fano_profile,
        helium_oscillator_strength_sum,
    )
    from ..atto_interferometry.transient_absorption import HeliumModel, dressed_kernel
    key, out = "engines_fano", []
    base = HeliumModel.build(n_max=4, l_max=2)
    w_ir = 1.55 / AU_EV
    kw = dict(omega_ir=w_ir, ir_intensity=2e12, dt=1.0)
    args = (np.array([15.0]) * w_ir, np.array([0.0, 400.0]), np.linspace(20, 26, 61) / AU_EV)
    k0 = dressed_kernel(base, *args, **kw)
    k1 = dressed_kernel_fano(FanoHelium.build(base, continuum=False, background=False), *args, **kw)
    same = bool(np.array_equal(k0["d"], k1["d"]))
    out.append(ValidationResult(key, "continuum_off_is_the_2190_kernel", same, float(np.max(np.abs(k0["d"] - k1["d"]))),
                                "with the continuum, the background and the resonances switched off the kernel is the bound one, "
                                "bit for bit", detail="helium to n = 4, H15 of 800 nm, delays 0 and 400 a.u."))
    r = DOMKE_1996["sp2+"]
    res = [FanoResonance("sp2+", r["energy_ev"] / AU_EV, r["gamma_mev"] / 1000 / AU_EV, r["q"], DOMKE_1996_SOURCE)]
    m = FanoHelium.build(base, continuum=False, background=True, resonances=res)
    om = np.linspace(59.6, 60.7, 221) / AU_EV
    k = dressed_kernel_fano(m, np.array([r["energy_ev"] / AU_EV]), np.array([0.0]), om, omega_ir=w_ir, ir_intensity=1e-6, dt=0.5,
                            xuv_fwhm=0.3 / AU_FS)
    sig = absorption_cross_section(k)[0]

    def f(x, s, qq, E, G):
        return s * fano_profile(2 * (x - E) / G, qq)
    p, _ = curve_fit(f, om, sig, p0=[float(m.background_sigma(om[110:111])[0]), -2.5, 60.1 / AU_EV, 0.03 / AU_EV])
    ok = bool(abs(p[1] / r["q"] - 1) < 0.01 and abs(p[2] * AU_EV - r["energy_ev"]) < 1e-3 and abs(p[3] * AU_EV * 1000 / r["gamma_mev"] - 1) < 0.03)
    out.append(ValidationResult(key, "weak_ir_gives_the_fano_line_with_its_q", ok, float(p[1]),
                                "without the IR the absorption at sp2+ is a Fano line with the imported q, energy and width (within "
                                "1 %, 1 meV and 3 %) on the model's direct-ionization background",
                                detail=f"fitted q {p[1]:.3f} (Domke {r['q']}), E {p[2] * AU_EV:.4f} eV ({r['energy_ev']}), Gamma "
                                       f"{p[3] * AU_EV * 1000:.1f} meV ({r['gamma_mev']}); background "
                                       f"{m.background_sigma(np.array([r['energy_ev'] / AU_EV]))[0] * 28.0028520:.2f} Mb"))
    s = helium_oscillator_strength_sum(n_max=20, e_max=40.0, dE=0.05)
    out.append(ValidationResult(key, "oscillator_strengths_sum_to_one", bool(abs(s["total"] - 1) < 5e-3), float(s["total"] - 1),
                                "the single-active-electron helium (Tong-Lin) has bound and continuum oscillator strengths that sum to "
                                "one within 0.5 % (Thomas-Reiche-Kuhn)",
                                detail=f"bound np {s['bound']:.4f} (+ {s['bound_tail']:.4f} beyond n = 20), continuum {s['continuum']:.4f} "
                                       f"(+ {s['continuum_tail']:.4f} beyond 40 a.u.); f(1s-2p) = {s['f_2p']:.4f}"))
    mc = FanoHelium.build(base, continuum=True, background=False)
    from ..tdse3d.continuum import photoionization_cross_section
    from ..tdse3d.potentials import TongLin
    sel = mc.cont_l == 1
    wc = mc.cont_energies[sel]
    weight = 4 * np.pi**2 / 137.035999084 * wc * mc.cont_zg[sel] ** 2 / (0.1 / AU_EV)
    ref = photoionization_cross_section(TongLin("He"), 1, 0, wc)["sigma"] * mc.ground_scale**2
    dev = float(np.max(np.abs(weight / ref - 1)))
    out.append(ValidationResult(key, "continuum_pseudo_states_carry_the_continuum", bool(dev < 2e-3), dev,
                                "the ground-state dipoles of the continuum pseudo-states carry the photoionization cross-section of "
                                "the model, scaled like the bound dipoles (within 0.2 %, the NIST threshold against the model's own)",
                                detail=f"{int(sel.sum())} p-wave pseudo-states at 24.84-29.64 eV: {dev:.1e}"))
    small = HeliumModel.build(n_max=2, l_max=1)
    res2 = [FanoResonance("sp2+", 60.15 / AU_EV, 0.036 / AU_EV, -2.77, DOMKE_1996_SOURCE),
            FanoResonance("sp3+", 63.66 / AU_EV, 0.008 / AU_EV, -2.58, DOMKE_1996_SOURCE),
            FanoResonance("dark", 61.9 / AU_EV, 0.07 / AU_EV, None, "model dark state")]
    C = np.zeros((3, 3))
    C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = 2.0
    mb = FanoHelium.build(small, continuum=False, background=True, resonances=res2, res_coupling=C)
    delays = np.arange(4.0, 44.0, 0.05) / AU_FS
    kb = dressed_kernel_fano(mb, np.array([62.0 / AU_EV]), delays, np.array([60.15 / AU_EV]), omega_ir=w_ir, ir_intensity=3e12,
                             ir_fwhm=4.0 / AU_FS, xuv_fwhm=0.25 / AU_FS, dt=0.3)
    sd = absorption_cross_section(kb)[:, 0]
    sd = sd - sd.mean()
    npad = 16 * sd.size
    fr = np.fft.rfftfreq(npad, d=delays[1] - delays[0]) * 2 * np.pi
    P = np.abs(np.fft.rfft(sd * np.hanning(sd.size), n=npad)) ** 2
    band = fr * AU_EV > 1.0
    period = float(2 * np.pi / fr[np.flatnonzero(band)[np.argmax(P[band])]] * AU_FS)
    expected = 4.135667696 / 3.51
    out.append(ValidationResult(key, "two_electron_wave_packet_beats_at_1p2_fs", bool(abs(period / expected - 1) < 0.005), period,
                                "sp2+ and sp3+ excited together and coupled by a delayed IR through a dark state: the absorption at sp2+ "
                                "beats with the period h / (63.66 - 60.15 eV) = 1.178 fs within 0.5 % (Ott et al. 2014)",
                                detail=f"period {period:.4f} fs from the delay scan 4-44 fs (model coupling through a dark state at 61.9 eV)"))
    return out


_ANALYTIC, _NA = "analytic", "n/a"
_CHOSEN = "chosen: representative parameters stated in the check"
ENGINES_META = {
    ("engines_uniform", "uniform_pair_is_exact_for_the_airy_integral"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_uniform", "stokes_multiplier_switches_the_subdominant_term"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_uniform", "complex_cutoff_follows_lewenstein"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_uniform", "uniform_lines_follow_the_grid_through_the_cutoff"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_uniform", "uniform_tail_is_the_orbit_models_airy_tail_in_the_limit"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_uniform", "orbit_cells_rescored_with_uniform_tails"): dict(
        kind="reference", parameter_source="shipped: docs/data/clamp_theory.json (uniform_rescore; docs/clamp_theory.py uniform)"),
    ("engines_continuum", "coulomb_waves_have_no_short_range_phase"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_continuum", "stobbe_cross_section_of_hydrogen"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_continuum", "length_and_acceleration_forms_agree"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_continuum", "seaton_threshold_phase_equals_the_quantum_defect"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_continuum", "argon_cooper_minimum"): dict(kind="signature", parameter_source="published: Tong and Lin, J. Phys. B 38, 2593 (2005)"),
    ("engines_continuum", "qrs_identity_with_plane_waves"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_continuum", "qrs_hydrogen_equals_coulomb_sfa"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_continuum", "qrs_photoelectron_plateau_within_a_factor_3_of_3d"): dict(
        kind="reference", parameter_source="stored: the photoelectron and bunching runs, the 3D TDSE of argon and the first-Born SFA"),
    ("engines_numerics", "krylov_defect_bound_holds"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_numerics", "magnus_schemes_have_their_orders"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_numerics", "adaptive_steps_meet_the_tolerance"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_numerics", "split_operator_error_is_second_order"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_numerics", "isurf_gives_first_order_photoionization"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_numerics", "window_operator_finds_the_populations"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_source", "field_free_kernel_is_the_sum_over_states"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_source", "driven_kernel_is_hermitian_and_positive"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_source", "gaussian_state_is_physical"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_source", "weak_coupling_matches_exact_two_mode_qed"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_fano", "continuum_off_is_the_2190_kernel"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_fano", "weak_ir_gives_the_fano_line_with_its_q"): dict(
        kind=_ANALYTIC, parameter_source="published: Domke et al., PRA 53, 1424 (1996) (via arXiv:1709.07639, Table 1)"),
    ("engines_fano", "oscillator_strengths_sum_to_one"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_fano", "continuum_pseudo_states_carry_the_continuum"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_fano", "two_electron_wave_packet_beats_at_1p2_fs"): dict(
        kind="signature", parameter_source="published energies (Domke et al. 1996); model dark-state coupling"),
}


def register(validators: dict, meta: dict) -> None:
    """Add the records of the SFA-level engines."""
    validators["engines_uniform"] = _uniform_validator
    validators["engines_continuum"] = _continuum_validator
    validators["engines_numerics"] = _numerics_validator
    validators["engines_source"] = _source_validator
    validators["engines_fano"] = _fano_validator
    meta.update(ENGINES_META)
