# SPDX-License-Identifier: MIT
"""The SFA-level engines: the computations behind the records ``engines_*``, the consistency cells uniform-sfa-cutoff,
qrs-sfa-identity and atomic-source-qed-fock, the re-scored orbit and Coulomb cells, the supplement's section and its
figure, stored in
docs/data/engine_numbers_sfa.json and the packaged copy src/ultrafastq/benchmarks/data/engine_cells_sfa.json.

    python docs/engine_numbers_sfa.py [part ...]     # parts: uniform qrs numerics source fano harness (default: all)

* ``uniform``: cell uniform-sfa-cutoff (the uniform pair against the grid lines of the periodic SFA through the cutoff, five
  configurations), the complex cutoff F(I_p/U_p), the curves of Kr at 1600 nm, and the re-score of the orbit cells with
  uniform tails (from docs/data/clamp_theory.json, section uniform_rescore: ``python docs/clamp_theory.py uniform``).
* ``qrs``: Coulomb waves, Stobbe, Seaton, argon's Cooper minimum, cell qrs-sfa-identity (plane-wave identity, hydrogen
  against coulomb_sfa), the recombination factor of argon, and the photoelectron plateau of the photoelectron and bunching runs re-scored
  with the exact backscattering cross-section.
* ``numerics``: the orders of the Magnus schemes, the split operator's step error in the 1D atom, iSURF on
  irECS against long tSURFF and first-order perturbation theory.
* ``source``: cell atomic-source-qed-fock (the kernel of the 1D atom against the exact two-mode QED wavefunction) against the coupling.
* ``fano``: the Fano line, the 1.2 fs beat, the oscillator-strength sum and the background.
* ``harness``: the CPU baseline of the engine harness (docs/data/engine_harness_cpu.json).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
OUT = HERE / "data" / "engine_numbers_sfa.json"
PKG = HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "engine_cells_sfa.json"
HARNESS = HERE / "data" / "engine_harness_cpu.json"
AU_EV = 27.211386245988
AU_FS = 0.02418884326585747


def _w(nm):
    return 1239.84193 / nm / AU_EV


def _E0(I):
    return float(np.sqrt(I / 3.50944758e16))


def part_uniform() -> dict:
    from ultrafastq.semiclassical.saddlepoint import GaussianBound
    from ultrafastq.semiclassical.uniform import complex_cutoff, uniform_spectrum, uniform_vs_grid
    cases = [("Kr", 0.5145, 1600, 1e14), ("H", 0.5, 1600, 1e14), ("Kr", 0.5145, 2000, 1e14), ("Kr", 0.5145, 1600, 2e14),
             ("Kr", 0.5145, 800, 1e14)]
    c4 = []
    curves = None
    for name, Ip, lam, I in cases:
        r = uniform_vs_grid(_E0(I), _w(lam), Ip)
        c4.append({"atom": name, "Ip": Ip, "wavelength_nm": lam, "intensity": I, "Up_over_omega": r["Up_over_omega"],
                   "uniform": r["uniform"], "spa": r["spa"], "match": r["match"], "classical_cutoff_order": r["classical_cutoff_order"]})
        if curves is None:
            curves = {"orders": [float(x) for x in r["orders"]], "used": [bool(x) for x in r["used"]],
                      "grid_db": [float(x) for x in r["grid_db"]],
                      "uniform_db": [float(x) for x in r["uniform_db"]], "spa_db": [float(x) for x in r["spa_db"]],
                      "classical_cutoff_order": r["classical_cutoff_order"]}
        print(f"uniform-sfa-cutoff {name} {lam} nm {I:.0e}: uniform rms {r['uniform']['window']['rms']:.3f}, cutoff max {r['uniform']['cutoff']['max']:.3f}; "
              f"SPA cutoff max {r['spa']['cutoff']['max']:.1f}", flush=True)
    w, Ip = 0.057, 0.5
    F = []
    for ratio in (4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01):
        c = complex_cutoff(np.sqrt(4 * w * w * Ip / ratio), w, Ip)
        F.append({"Ip_over_Up": ratio, "F": float(c["F"]), "imag_order": float(c["order_c"].imag), "converged": bool(c["converged"])})
    q = np.arange(81.0, 104.0, 2.0)
    pl = uniform_spectrum(_E0(1e14), _w(1600), GaussianBound(0.5145), q)
    plateau = float(np.max(np.abs(pl["uniform"] - pl["spa"]) / (np.abs(pl["short"]) + np.abs(pl["long"]))))
    a4 = json.load(open(HERE / "data" / "clamp_theory.json"))
    ru, rb = a4["uniform_rescore"], a4["unbiased_retest"]
    rescore = {"source": ru["source"], "summary_uniform": ru["summary"], "summary_airy": rb["summary"],
               "change_against_airy": ru["change_against_airy"], "shapes": ru["shapes"], "model_x_6db": ru["model_x_6db"],
               "model_x_25db": ru["model_x_25db"],
               "points": [{k: p[k] for k in ("key", "n_cycles", "orbit_c_peak_envelope", "orbit_c_comb", "airy_c_peak_envelope",
                                             "airy_c_comb", "sfa_c_peak_envelope", "sfa_c_median")} for p in ru["points"]]}
    return {"c4": c4, "c4_tolerance": 0.15, "curves_kr1600": curves, "complex_cutoff": F, "plateau_uniform_minus_spa": plateau,
            "orbit_rescore": rescore}


def part_qrs() -> dict:
    from ultrafastq.semiclassical.coulomb_sfa import photoionization_cross_sections, recombination_correction
    from ultrafastq.semiclassical.qrs import plateau_factor, qrs_factor
    from ultrafastq.tdse3d.continuum import (
        coulomb_phase,
        phase_shifts,
        photoionization_cross_section,
        quantum_defects,
        recombination_dipole,
    )
    from ultrafastq.tdse3d.potentials import Coulomb, CustomPotential, TongLin
    H, Ar = Coulomb(1.0), TongLin("Ar")
    free = CustomPotential(lambda r: 0 * r, lambda r: 0 * r, z_origin=0.0, name="free")
    out: dict = {}
    w = np.array([0.6, 1.0, 2.0, 4.0])
    k = np.sqrt(2 * (w - 0.5))
    pi = photoionization_cross_section(H, 1, 0, w)
    pa = photoionization_cross_section(H, 1, 0, w, form="acceleration")
    out["stobbe_max_rel"] = float(np.max(np.abs(pi["sigma"] / photoionization_cross_sections(k)["exact"] - 1)))
    out["gauge_max_rel"] = float(np.max(np.abs(pa["sigma"] / pi["sigma"] - 1)))
    pw = recombination_dipole(H, 1, 0, w - 0.5, plane_wave=True)["d"]
    from ultrafastq.semiclassical.saddlepoint import Hydrogenic1s
    out["plane_wave_dipole_max_rel"] = float(np.max(np.abs(pw / Hydrogenic1s(0.5).dipole(k) - 1)))
    seaton = {}
    for l in (0, 1, 2):
        qd = quantum_defects(Ar, l, 12)
        mu0 = float(np.polyfit(qd["energies"][-6:], qd["mu_mod_1"][-6:], 2)[-1])
        Es = np.array([0.001, 0.002, 0.004, 0.006, 0.01])
        d0 = float(np.mod(np.polyfit(Es, phase_shifts(Ar, Es, l) / np.pi, 2)[-1], 1.0))
        seaton[str(l)] = {"mu": mu0, "delta_over_pi": d0, "difference": float((mu0 - d0 + 0.5) % 1 - 0.5)}
    out["seaton_argon"] = seaton
    wc = np.linspace(30.0, 50.0, 81) / AU_EV
    pc = photoionization_cross_section(Ar, 3, 1, wc)
    R2 = pc["R"][2]
    s = np.nonzero(np.diff(np.sign(R2)))[0][0]
    out["cooper_minimum_ev"] = float((wc[s] - R2[s] * (wc[s + 1] - wc[s]) / (R2[s + 1] - R2[s])) * AU_EV)
    out["cooper_sigma_min_ev"] = float(wc[np.argmin(pc["sigma"])] * AU_EV)
    q = np.arange(11.0, 43.0, 2.0)
    fi = qrs_factor(Ar, 3, 1, q, 0.057, Ip=0.5792, sfa_dipole="plane_wave", continuum_potential=free)
    fh = qrs_factor(H, 1, 0, q, 0.057, Ip=0.5)
    fa = qrs_factor(Ar, 3, 1, q, 0.057, Ip=0.5792)
    out["c5_identity_max"] = float(np.max(np.abs(fi["C"][fi["above"]] - 1)))
    out["c5_hydrogen_max"] = float(np.max(np.abs(np.abs(fh["C"][fh["above"]]) ** 2 / recombination_correction(q, 0.057, 0.5)[fh["above"]] - 1)))
    kk = np.sqrt(2 * (q * 0.057 - 0.5))
    ph = np.angle(fh["C"] * np.exp(-1j * coulomb_phase(1, -1 / kk)))
    out["c5_hydrogen_phase_max"] = float(np.max(np.minimum(np.abs(ph), np.abs(np.abs(ph) - np.pi))))
    out["argon_factor"] = {"orders": [float(x) for x in q], "C2_hydrogenic": [float(x) for x in np.abs(fa["C"]) ** 2],
                           "exact_over_plane_wave": [float(x) if np.isfinite(x) else None for x in
                                                     np.abs(fa["d_exact"] / fa["d_plane_wave"]) ** 2]}
    out["hydrogen_factor"] = {"orders": [float(x) for x in q], "C2": [float(x) for x in np.abs(fh["C"]) ** 2]}
    r8 = json.load(open(HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "long_runs/2026-10-10_bunching_photoelectrons.json"))["r8_2"]
    plateau = {}
    for key in ("x0.35_length_dt1", "x0.5_length_dt1", "x0.7_length_dt1"):
        run = r8["runs"][key]
        pf = plateau_factor(Ar, run["Up"], 0.5792, _E0(run["intensity"]))
        rat = r8["plateau_height_3d_over_sfa_tonglin"][key]
        plateau[key] = {"factor": pf["factor"], "min": pf["min"], "max": pf["max"], "ratio_3d_over_sfa_tonglin": rat,
                        "ratio_3d_over_qrs": rat / pf["factor"], "E_return": [float(pf["E_return"][0]), float(pf["E_return"][-1])],
                        "exact_dcs": [float(x) for x in pf["exact_dcs"]], "born_dcs": [float(x) for x in pf["born_dcs"]]}
        print(f"plateau {key}: QRS factor {pf['factor']:.3f}, 3D/SFA {rat:.2f} -> {rat / pf['factor']:.2f}", flush=True)
    out["plateau_rescore"] = plateau
    out["plateau_tolerance_log10"] = float(np.log10(3.0))
    return out


def part_numerics() -> dict:
    from scipy.sparse.linalg import LinearOperator, eigsh

    from ultrafastq.media.tdse1d import TDSEAtom1D
    from ultrafastq.numerics.propagators import FieldHamiltonian, convergence_order
    from ultrafastq.tdse3d.continuum import FINE_STRUCTURE, photoionization_cross_section
    from ultrafastq.tdse3d.flux import irecs_surface_run, isurf_spectrum, partial_wave_spectrum
    from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    from ultrafastq.tdse3d.potentials import Coulomb, TruncatedPotential
    from ultrafastq.tdse3d.pulses import VectorPotentialPulse
    from ultrafastq.tdse3d.tsurff import tsurff_spectrum
    out: dict = {}
    rng = np.random.default_rng(7)
    H0 = np.diag(np.linspace(-1, 1, 8))
    X = rng.standard_normal((8, 8))
    X = (X + X.T) / 2
    Hd = FieldHamiltonian(lambda x: H0 @ x, (lambda x: X @ x,), (lambda t: 0.8 * np.cos(1.3 * t),))
    psi0 = np.zeros(8, complex)
    psi0[0] = 1
    out["orders"] = {s: [float(x) for x in convergence_order(Hd, psi0, 0.0, 6.0, s, [20, 40, 80])["orders"]] for s in ("midpoint", "cfm4", "cfm6")}
    w, E0 = 0.057, _E0(1e14)
    t = np.linspace(0, 2 * 2 * np.pi / w, 201)
    field = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(w * t)
    at = TDSEAtom1D(x_max=200.0, n_x=2048, dt=0.05, mask_fraction=0.0)
    n = at.x.size
    Hop = LinearOperator((n, n), matvec=lambda v: np.fft.ifft(0.5 * at.k**2 * np.fft.fft(v)) + at.V * v, dtype=complex)
    _, vec = eigsh(Hop, k=1, which="SA", tol=1e-13, v0=np.abs(at.psi0))
    g = vec[:, 0] / np.sqrt(np.sum(np.abs(vec[:, 0]) ** 2) * at.dx)
    at.psi0 = g * np.sign(np.real(g[n // 2]))
    ref = at.propagate_magnus(field, t, "cfm6", dt=0.05)
    split = {}
    for dt in (0.1, 0.05, 0.025):
        a2 = TDSEAtom1D(x_max=200.0, n_x=2048, dt=dt, mask_fraction=0.0)
        a2.psi0 = at.psi0
        split[str(dt)] = float(np.max(np.abs(a2.propagate(field, t, record_flux=False)["dipole"] - ref["dipole"])))
    c4 = at.propagate_magnus(field, t, "cfm4", dt=0.2)
    out["tdse1d"] = {"split_dipole_error": split, "cfm4_dt_0p2_error": float(np.max(np.abs(c4["dipole"] - ref["dipole"]))),
                     "what": "H-like 1D atom, 800 nm, 1e14 W/cm^2, two cycles; the reference is CFM6 at 0.05 a.u."}
    print("split", split, flush=True)
    pot = TruncatedPotential(Coulomb(1.0), r_cut=20.0, width=5.0)
    b = list(np.round(np.arange(0, 2.0001, 0.25), 10)) + list(np.arange(3.0, 40.0001, 1.0))
    bs = ECSRadialBasis(np.array(b), 10, R0=30.0, theta=0.3, n_inf=24, alpha=0.6)
    atom = ECSVelocityAtom(pot, basis=bs, l_max=3, m=0, l_init=0, n_bound=2)
    pulse = VectorPotentialPulse(E0=0.003, omega=1.0, n_cycles=10)
    E = np.linspace(0.25, 0.75, 51)
    short = irecs_surface_run(atom, pulse, 24.0, dt=0.02, pts_per_cycle=40)
    iso = isurf_spectrum(atom, short, E)
    long = irecs_surface_run(atom, pulse, 24.0, dt=0.02, pts_per_cycle=40, post_time=200.0)
    ts = tsurff_spectrum(long["record"], E)
    alone = tsurff_spectrum(short["record"], E)
    Ip = -float(np.real(atom.E_init))
    sig = photoionization_cross_section(pot, 1, 0, E + Ip)["sigma"]
    tt = np.linspace(0, pulse.tau, 20001)
    Ew = np.array([np.trapezoid(pulse.field(tt) * np.exp(1j * om * tt), tt) for om in E + Ip])
    pt = sig * np.abs(Ew) ** 2 / (4 * np.pi**2 * FINE_STRUCTURE * (E + Ip))
    pk = int(np.argmax(ts["dPdE"]))
    rel = np.abs(iso["dPdE"] / ts["dPdE"] - 1)
    pw = partial_wave_spectrum(iso, atom.l_values)
    out["isurf"] = {"peak_rel_to_long_tsurff": float(rel[pk]), "max_rel_to_long_tsurff": float(rel[ts["dPdE"] > 0.01 * ts["dPdE"].max()].max()),
                    "tsurff_alone_share_at_peak": float(alone["dPdE"][pk] / ts["dPdE"][pk]),
                    "first_order_over_long_tsurff_at_peak": float(pt[pk] / ts["dPdE"][pk]),
                    "yield_isurf": float(iso["yield"]), "yield_long": float(ts["yield"]), "yield_first_order": float(np.trapezoid(pt, E)),
                    "p_wave_share": float(pw["dPdE_l"][pk, 1] / pw["dPdE"][pk]), "post_time": 200.0,
                    "energies": [float(x) for x in E], "dPdE_isurf": [float(x) for x in iso["dPdE"]],
                    "dPdE_long": [float(x) for x in ts["dPdE"]], "dPdE_alone": [float(x) for x in alone["dPdE"]],
                    "dPdE_first_order": [float(x) for x in pt]}
    print("isurf", {k: v for k, v in out["isurf"].items() if not isinstance(v, list)}, flush=True)
    return out


def part_source() -> dict:
    from ultrafastq.qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom
    from ultrafastq.sources.atomic import gaussian_covariance, tdse_source
    rows = []
    for L_C in (1e6, 1e7, 1e8, 1e10):
        lam = np.sqrt(8 * np.pi / L_C)
        atom = ModelAtom(ElectronGrid(length=120.0, spacing=0.4), potential="neon", coupling=lam, absorber_width=0.0)
        q = HarmonicModeQED(atom=atom, omega=0.057, orders=(3, 5), intensity_w_cm2=1e14, fock_cutoff=1, dt=0.05, cycles=2.0)
        rdm = q.propagate(order=4)["photon_rdm"]
        m = rdm.shape[0]
        n_qed = [sum(i * np.real(rdm[i, j, i, j]) for i in range(m) for j in range(m)),
                 sum(j * np.real(rdm[i, j, i, j]) for i in range(m) for j in range(m))]
        a_qed = [abs(sum(np.sqrt(k) * rdm[k, l, k - 1, l] for k in range(1, m) for l in range(m))) ** 2,
                 abs(sum(np.sqrt(l) * rdm[k, l, k, l - 1] for k in range(m) for l in range(1, m))) ** 2]
        T = q.duration()
        t = np.linspace(0, T, int(round(T / 0.05)) + 1)

        def field(tt, q=q):
            return q.field * float(q.envelope(np.array([tt]))[0]) * np.cos(q.omega * tt)
        src = tdse_source(atom, field, t, omega=q.omega, orders=list(q.orders), coupling=1.0, stride=4, dt=0.05, envelope=q.envelope(t))
        mo = src.cumulants().moments()
        c = q.mode_couplings()
        n_src = c**2 * (np.abs(mo.alpha) ** 2 + np.real(np.diag(mo.normal)))
        nu = gaussian_covariance(mo, c, 1.0)["symplectic_eigenvalues"]
        rows.append({"cavity_length": L_C, "coupling": float(lam), "n_qed": [float(x) for x in n_qed], "n_kernel": [float(x) for x in n_src],
                     "coherent_qed": [float(x) for x in a_qed], "coherent_kernel": [float(x) for x in c**2 * np.abs(mo.alpha) ** 2],
                     "ratio": [float(a / b) for a, b in zip(n_src, n_qed)], "symplectic_minus_half": [float(x - 0.5) for x in nu]})
        print(f"atomic-source-qed-fock L_C {L_C:.0e}: ratios {rows[-1]['ratio']}", flush=True)
    return {"c7": rows, "c7_tolerance": 0.01, "setup": "neon model atom (soft Coulomb), 800 nm, 1e14 W/cm^2, two cycles (sin^2), "
            "modes H3 and H5, Fock cutoff 1, no absorber, 120 a.u. box at 0.4 a.u.; the kernel with Yoshida steps of 0.05 a.u. "
            "and source times every 0.2 a.u."}


def part_fano() -> dict:
    from scipy.optimize import curve_fit

    from ultrafastq.atto_interferometry.fano import (
        DOMKE_1996,
        DOMKE_1996_SOURCE,
        FanoHelium,
        FanoResonance,
        absorption_cross_section,
        dressed_kernel_fano,
        fano_profile,
        helium_oscillator_strength_sum,
    )
    from ultrafastq.atto_interferometry.transient_absorption import HeliumModel, dressed_kernel
    out: dict = {}
    base = HeliumModel.build(n_max=4, l_max=2)
    w_ir = 1.55 / AU_EV
    args = (np.array([15.0]) * w_ir, np.array([0.0, 400.0]), np.linspace(20, 26, 61) / AU_EV)
    k0 = dressed_kernel(base, *args, omega_ir=w_ir, ir_intensity=2e12, dt=1.0)
    k1 = dressed_kernel_fano(FanoHelium.build(base, continuum=False, background=False), *args, omega_ir=w_ir, ir_intensity=2e12, dt=1.0)
    out["bound_identity_max"] = float(np.max(np.abs(k0["d"] - k1["d"])))
    r = DOMKE_1996["sp2+"]
    res = [FanoResonance("sp2+", r["energy_ev"] / AU_EV, r["gamma_mev"] / 1000 / AU_EV, r["q"], DOMKE_1996_SOURCE)]
    m = FanoHelium.build(base, continuum=False, background=True, resonances=res)
    om = np.linspace(59.6, 60.7, 441) / AU_EV
    k = dressed_kernel_fano(m, np.array([r["energy_ev"] / AU_EV]), np.array([0.0]), om, omega_ir=1.55 / AU_EV, ir_intensity=1e-6,
                            dt=0.5, xuv_fwhm=0.3 / AU_FS)
    sig = absorption_cross_section(k)[0]

    def f(x, s, q, E, G):
        return s * fano_profile(2 * (x - E) / G, q)
    p, _ = curve_fit(f, om, sig, p0=[float(m.background_sigma(om[220:221])[0]), -2.5, 60.1 / AU_EV, 0.03 / AU_EV])
    out["fano_fit"] = {"q": float(p[1]), "energy_ev": float(p[2] * AU_EV), "gamma_mev": float(p[3] * AU_EV * 1000),
                       "input": r, "sigma_bg_mb": float(m.background_sigma(np.array([r["energy_ev"] / AU_EV]))[0] * 28.0028520),
                       "omega_ev": [float(x * AU_EV) for x in om[::4]], "sigma_mb": [float(x * 28.0028520) for x in sig[::4]]}
    small = HeliumModel.build(n_max=2, l_max=1)
    res2 = [FanoResonance("sp2+", 60.15 / AU_EV, 0.036 / AU_EV, -2.77, DOMKE_1996_SOURCE),
            FanoResonance("sp3+", 63.66 / AU_EV, 0.008 / AU_EV, -2.58, DOMKE_1996_SOURCE),
            FanoResonance("dark", 61.9 / AU_EV, 0.07 / AU_EV, None, "model dark state")]
    C = np.zeros((3, 3))
    C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = 2.0
    mb = FanoHelium.build(small, continuum=False, background=True, resonances=res2, res_coupling=C)
    delays = np.arange(4.0, 44.0, 0.05) / AU_FS
    kb = dressed_kernel_fano(mb, np.array([62.0 / AU_EV]), delays, np.array([60.15 / AU_EV]), omega_ir=1.55 / AU_EV,
                             ir_intensity=3e12, ir_fwhm=4.0 / AU_FS, xuv_fwhm=0.25 / AU_FS, dt=0.3)
    s = absorption_cross_section(kb)[:, 0]
    s0 = s - s.mean()
    npad = 16 * s.size
    fr = np.fft.rfftfreq(npad, d=delays[1] - delays[0]) * 2 * np.pi
    P = np.abs(np.fft.rfft(s0 * np.hanning(s0.size), n=npad)) ** 2
    band = fr * AU_EV > 1.0
    peak = float(fr[np.flatnonzero(band)[np.argmax(P[band])]])
    out["beat"] = {"energy_ev": peak * AU_EV, "period_fs": 2 * np.pi / peak * AU_FS, "expected_period_fs": 4.135667696 / 3.51,
                   "delays_fs": [float(x * AU_FS) for x in delays[::2]], "sigma_mb": [float(x * 28.0028520) for x in s[::2]],
                   "coupling": "model: dark state at 61.9 eV (70 meV), dipoles 2 a.u. to both resonances"}
    out["trk"] = helium_oscillator_strength_sum(n_max=20, e_max=40.0, dE=0.05)
    print("fano", out["fano_fit"]["q"], out["beat"]["period_fs"], out["trk"]["total"], flush=True)
    return out


def part_harness() -> dict:
    from ultrafastq.benchmarks.performance import engine_harness
    r = engine_harness(quick=False, repeats=2)
    HARNESS.write_text(json.dumps(r, indent=1, sort_keys=True) + "\n")
    return {"engines": {k: {"exponent": v["exponent"], "seconds_largest": v["seconds"][-1], "size_largest": v["sizes"][-1]}
                        for k, v in r["engines"].items()}, "machine": r["machine"]}


def main(parts):
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, fn in (("uniform", part_uniform), ("qrs", part_qrs), ("numerics", part_numerics), ("source", part_source),
                     ("fano", part_fano), ("harness", part_harness)):
        if name in parts or "all" in parts:
            t0 = time.time()
            data[name] = fn()
            data[name]["runtime_s"] = round(time.time() - t0, 1)
            print(name, data[name]["runtime_s"], "s", flush=True)
    data["note"] = "docs/engine_numbers_sfa.py; records engines_*; consistency cells uniform-sfa-cutoff, qrs-sfa-identity and atomic-source-qed-fock and the re-scores"
    txt = json.dumps(data, indent=1, sort_keys=True, default=float) + "\n"
    OUT.write_text(txt)
    PKG.write_text(txt)


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
