"""The molecular and uncertainty engines: the numbers that the records ``coulomb_orbits_caustics``,
``harmonic_sources_from_tables`` and ``expansion_routes_fixed_field`` and the records of
``benchmarks.records_engines_molecules_uq`` read.

Parts (``python docs/engine_numbers_molecules_uq.py <part> [...]``; each writes src/ultrafastq/benchmarks/data/engines/<part>.json):

* ``full_tail_tdse`` -- the reference of the Coulomb orbits: hydrogen's photoelectron map from the 3D TDSE with the Coulomb tail kept to
  100 a.u. (iSURF on irECS, velocity gauge), the pulse of the Coulomb-orbit study (800 nm, 1e14 W/cm^2, four cycles, field-defined sin^2), at
  l_max 60, dt 0.05: the base had l_max 100, and its l_max 60 partner lay within 1e-4 of it in every measure
  of cell coulomb-orbits-sfa-identity on the cluster; this run is that partner, recomputed here (about an hour on one core).  ``--ingest NPZ``
  takes the output of the worker run of the TDCIS, UPPE and orbit runs with the same settings (``pb5tdse --pulse field --lmax 60 --R 100 --dt
  0.05``) instead of recomputing; the two are the same calls of the library.
* ``caustics`` -- the quantum orbits of hydrogen with the uniform (Airy) sum at the folds of the
  final-momentum map (``strong_field.orbits.coulomb_quantum_orbits(caustics="uniform")``), against the full-tail
  reference; the hard-recollision cut of the shipped study (1 a.u.) and its variants 0.5 and 0.25 a.u.; the pairs of
  orbits with Jacobians of opposite sign and how close they come to a fold.
* ``expansion_routes`` -- the expansion routes at fixed field: the exact electron-photon amplitudes of the
  converged-plateau runs (and of the headroom and replica runs at 196 photons) against the semiclassical response at the coherent amplitude (the normally ordered value, the P route, exact
  for a coherent driver) and its Wigner and Husimi averages by Gauss-Hermite quadrature (12 and 16 nodes per real
  direction), at 196, 400 and 784 driver photons.
* ``expansion_exact_partners`` -- the exact solution at 784 and 196 photons with half the time step, with the absorber of fixed
  strength per unit time (``qedhhg.ModelAtom.absorber_step``) and with the mask of the converged-plateau runs applied once per step, and at 784
  photons with twice the photon points (about 1.5, 0.6, 1.5, 0.6 and 1.5 hours); ``--ingest DIR`` takes the outputs of
  the same runs from DIR (exact_a28_dt2_cap.json, exact_a14_dt2_cap.json, exact_a28_pp2.json, exact_a28_dt2.json,
  exact_a14_dt2.json). The P route at half and a quarter of the step with either absorber for the three photon numbers
  (seconds), computed in every case.
* ``rzt_table`` -- the thin-target part of cell uppe-envelope-limit: the (r, z, t) level of an argon jet (the analytic Gaussian
  focus, 2e14 W/cm^2, w0 = 30 um, 50 um at 1 mbar) with its sources read from response tables of its own driver
  (``propagation.rzt.gaussian_table_response``; 33 and 65 intensities, 16 phases, short trajectories) against the
  time-resolved sources at every point; the bias of the interpolated source reading (the FFT samples interpolated at
  the orders) on the same jet; and the 3D response table of hydrogen of the TDCIS, UPPE and orbit runs in a thin target,
  against the SFA table on the same nodes (about 40 minutes).
* ``rzt_exact_reading`` -- a diagnostic for the xenon, RMT and absorber runs, not a prediction: the factor by which the interpolated
  reading scaled each order's yield, |S_interp / S_exact|^2, at the jet's centre on the axis for every stored
  shot of the headroom and replica runs (its own intensity, position and sampling; the Gaussian pulse of the (r, z, t) level), the
  stored yields divided by it, and the BSV end and the coherent configurations' ends recomputed as
  docs/long_runs/2026-10-15_headroom_replicas/analysis.py does (minutes). One point stands for the jet, whose points emit at other times, so the factor
  (1e-4 to 29) only shows that the interpolated reading can move the headroom and replica runs' ends; the xenon, RMT and absorber runs rerun the shots.

* ``field_object`` -- the field object's round trips (drivers, phase-space and multimode Gaussian states, spectra,
  SI units, temporal modes) and its exact and tangent maps (a dispersive element; the UPPE in argon).
* ``emulators`` -- polynomial chaos against the Ishigami function's Sobol indices; PCE and GP averages over the
  CEP and a lognormal intensity against a dense quadrature; co-kriging of the 1D TDSE on the ADK yield against 12
  Gauss-Legendre and 41 equispaced TDSE runs (minutes).
* ``retrieval`` -- synthetic RABBITT, streaking (the JAX forward model) and ATA data, the linear-Gaussian posterior, the amortized posterior's coverage.
* ``supermodes`` -- cells supermodes-gaussian-limit and supermodes-fock-core (the Gaussian limit, the frame against the Fock core), positive P and
  truncated Wigner, TDVP on time bins, the frame's compression.
* ``maxwell_bloch`` -- cell maxwell-bloch-linear-closure: both noise variants against the two-point closure, g2, the exact cascade.
* ``tdcasscf`` -- cell tdcasscf-singles-tdcis: the frozen-orbital singles against TDCIS, one orbital against TDHF, the
  CAS(2, n) ladder of helium (minutes).
* ``molecular_channels`` -- an atom's single-centre channels against TDCIS; N2's single-centre
  Hartree-Fock against PySCF at l_max 8 and 12 (about 13 minutes).
* ``nuclear_motion`` -- TDA surfaces of neutral SiH4 along the totally symmetric stretch and the
  decoherence of the coherences of the B state.
* ``tddft_adapters`` -- the Octopus and SALMON readers and the runners' inputs of cell tddft-tdcis.
* ``nondipole_3d`` -- the photon-momentum identity of the 3D TDSE with the first-order nondipole terms against
  the partial waves, the 1/c^2 law, and the photoelectron's share of I_p/c at 800 nm from the atom's momentum on a box
  that keeps the photoelectrons (and from the photoelectrons' own momentum) against the nondipole SFA (about an hour).
* ``scts_qi`` -- SCTS-QI of hydrogen from the 3D TDSE's surface record against its tSURFF spectrum.
* ``xuv_tdcis_sbe`` -- the Henke index, the capillary's EH11 mode, TDCIS in the velocity gauge and with irECS, the
  supercell SBE with jitter, the SBE's Hartree term, ADMM.
* ``kraken_argon`` -- the spin-orbit TDCIS of argon's 3p and the two-channel purity model of KRAKEN's measurement.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PKG = ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "engines"
DATA = ROOT / "src" / "ultrafastq" / "benchmarks" / "data"
AU_I = 3.50944758e16

# ---------------------------------------------------------------------------------------------- the full-tail reference
I_H, OMEGA, N_CYC = 1.0e14, 0.057, 4
E_GRID = np.linspace(0.004, 0.85, 160)
N_THETA = 48
IRECS = {"order": 8, "inner": 2.0, "h_inner": 0.5, "growth": 1.3, "h_outer": 2.0, "theta": 0.3, "n_inf": 24, "alpha": 0.6,
         "scaled_extra": 10.0, "cut_width": 10.0}
REF = {"pulse": "field", "l_max": 60, "R": 100.0, "dt": 0.05, "pts_per_cycle": 200}
#: the cluster's run of the same settings (docs/long_runs/2026-10-22_tdcis_uppe_orbits/data/summary_phase_b.json, pb5/tdse_runs)
CLUSTER_ROW = "field_l60_R100_dt0.05"


def _tdse_bounds(R: float) -> tuple:
    """the grid: elements of 0.5 a.u. to 2 a.u., growing by 1.3 while below 2 a.u., then equal elements ending at the
    surface R and continuing about 10 a.u. beyond it (the scaled region and the infinite element start there)."""
    c = IRECS
    b = [0.0]
    while b[-1] < c["inner"] - 1e-12:
        b.append(min(c["inner"], b[-1] + c["h_inner"]))
    h = c["h_inner"]
    while h * c["growth"] < c["h_outer"]:
        h *= c["growth"]
        b.append(b[-1] + h)
    x0 = b[-1]
    n = int(math.ceil((R - x0) / c["h_outer"] - 1e-9))
    hu = (R - x0) / n
    b += [x0 + hu * k for k in range(1, n + 1)]
    b[-1] = float(R)
    m = max(1, int(round(c["scaled_extra"] / hu)))
    b += [R + hu * k for k in range(1, m + 1)]
    return np.array(b), float(b[-1])


def _tdse_compute() -> dict:
    from ultrafastq.tdse3d.flux import irecs_surface_run, isurf_spectrum
    from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    from ultrafastq.tdse3d.potentials import Coulomb, TruncatedPotential
    from ultrafastq.tdse3d.pulses import LibraryPulse
    R, L, dt = REF["R"], REF["l_max"], REF["dt"]
    bounds, R0 = _tdse_bounds(R)
    t0 = time.time()
    basis = ECSRadialBasis(bounds, IRECS["order"], R0=R0, theta=IRECS["theta"], n_inf=IRECS["n_inf"], alpha=IRECS["alpha"])
    atom = ECSVelocityAtom(TruncatedPotential(Coulomb(1.0), r_cut=R, width=IRECS["cut_width"]), basis=basis, l_max=L, m=0,
                           l_init=0, n_bound=1)
    pulse = LibraryPulse(float(np.sqrt(I_H / AU_I)), OMEGA, N_CYC)
    run = irecs_surface_run(atom, pulse, R, dt=dt, pts_per_cycle=REF["pts_per_cycle"])
    sp = isurf_spectrum(atom, run, E_GRID, n_theta=N_THETA)
    phi = run["phi"]
    post, tot = np.abs(sp["amplitude_post"]) ** 2, np.abs(sp["amplitude"]) ** 2
    return {"energies": sp["energies"], "cos_theta": sp["cos_theta"], "weights": sp["weights"], "dPdE_dOmega": sp["dPdE_dOmega"],
            "dPdE": sp["dPdE"], "yield_": float(sp["yield"]), "post_share": float(np.sum(post) / max(np.sum(tot), 1e-300)),
            "ground_population": float(abs(np.sum(atom.phi_init * phi[0])) ** 2), "E_init": float(np.real(atom.E_init)),
            "n_points": int(basis.n), "R0": R0, "seconds": time.time() - t0, "source": "computed"}


def _tdse_ingest(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    m = json.loads(str(z["meta"]))
    want = {"kind": "tdse", "smoke": False, "pulse": REF["pulse"], "l_max": REF["l_max"], "R": REF["R"], "dt": REF["dt"],
            "cycles": N_CYC, "intensity_wcm2": I_H, "omega": OMEGA}
    bad = {k: (m.get(k), v) for k, v in want.items() if m.get(k) != v}
    if bad or m.get("irecs") != IRECS or [float(x) for x in m["bounds"]] != [float(x) for x in _tdse_bounds(REF["R"])[0]]:
        raise SystemExit(f"{path}: not the reference's settings: {bad or 'the grid'}")
    return {"energies": z["energies"], "cos_theta": z["cos_theta"], "weights": z["weights"], "dPdE_dOmega": z["dPdE_dOmega"],
            "dPdE": z["dPdE"], "yield_": float(z["yield_"]), "post_share": float(z["post_share"]),
            "ground_population": float(z["ground_population"]), "E_init": float(z["E_init"]), "n_points": int(z["n_points"]),
            "R0": float(z["R0"]), "seconds": float(np.sum(z["seconds"])), "source": f"ingested: {Path(path).name} ({m['library']}, {m['host']})"}


def _shipped(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def part_full_tail_tdse(ingest=None) -> dict:
    from ultrafastq.benchmarks.records_engines_atoms import _orbits_hydrogen_measures
    r = _tdse_ingest(ingest) if ingest else _tdse_compute()
    h = _shipped("engines/orbits.json")["hydrogen"]
    td = {k: np.asarray(r[k]) for k in ("energies", "cos_theta", "weights", "dPdE_dOmega")}
    mm = _orbits_hydrogen_measures(td, h)
    cl = json.loads((ROOT / "docs" / "long_runs" / "2026-10-22_tdcis_uppe_orbits" / "data" / "summary_phase_b.json").read_text())["pb5"]["tdse_runs"][CLUSTER_ROW]
    models = {k: mm[k] for k in ("cqsfa_full", "cqsfa_truncated", "sfa")}
    dev = {"yield": abs(r["yield_"] / cl["yield"] - 1), "ground_population": abs(r["ground_population"] / cl["ground_population"] - 1),
           "measures": max(abs(models[k][q] - cl["models"][k][q]) for k in models for q in ("M1", "M3", "M4", "M5"))}
    print(f"full-tail TDSE (l_max {REF['l_max']}): yield {r['yield_']:.9f} (cluster {cl['yield']:.9f}), ground "
          f"{r['ground_population']:.9f}; measures within {dev['measures']:.1e} of the cluster's", flush=True)
    return {"settings": {**REF, "intensity_wcm2": I_H, "omega": OMEGA, "cycles": N_CYC, "irecs": IRECS, "n_theta": N_THETA,
                         "potential": f"TruncatedPotential(Coulomb(1), r_cut={REF['R']:g}, width={IRECS['cut_width']:g})"},
            "energies": [float(v) for v in r["energies"]], "cos_theta": [float(v) for v in r["cos_theta"]],
            "weights": [float(v) for v in r["weights"]], "dPdE_dOmega": [[float(v) for v in row] for row in r["dPdE_dOmega"]],
            "dPdE": [float(v) for v in r["dPdE"]], "yield": r["yield_"], "post_share": r["post_share"],
            "ground_population": r["ground_population"], "E_init": r["E_init"], "n_points": r["n_points"], "R0": r["R0"],
            "seconds": r["seconds"], "source": r["source"], "models": models, "tdse": mm["tdse"], "tdse_full_grid": mm["tdse_full_grid"],
            "cluster": {"row": CLUSTER_ROW, "yield": cl["yield"], "ground_population": cl["ground_population"], "models": cl["models"]},
            "against_the_cluster": dev,
            "cluster_base_l100": json.loads((ROOT / "docs" / "long_runs" / "2026-10-22_tdcis_uppe_orbits" / "data" / "summary_phase_b.json").read_text())
            ["pb5"]["tdse_partners_against_base"][CLUSTER_ROW]}


# ----------------------------------------------------------------------------------------------- the orbits at caustics
def _measures(td: dict, h: dict, M: np.ndarray) -> dict:
    """Cell coulomb-orbits-sfa-identity's measures (records_engines_atoms._orbits_measures on the orbits' grid) of an
    amplitude M against td."""
    from ultrafastq.benchmarks.records_engines_atoms import _orbits_measures
    E, x, S = (np.asarray(td[k], float) for k in ("energies", "cos_theta", "dPdE_dOmega"))
    ie, ia = np.asarray(h["ie"], int), np.asarray(h["ia"], int)
    lo, hi, om = float(h["window"][0]), float(h["window"][1]), float(h["omega"])
    xs = x[ia]
    o = np.argsort(xs)
    xs = xs[o]
    ws = np.gradient(xs)
    ref = _orbits_measures(E[ie], xs, ws, S[np.ix_(ie, ia)][:, o], om, lo, hi)
    dens = (np.sqrt(2 * E[ie])[:, None] * np.abs(M) ** 2)[:, o]
    r = _orbits_measures(E[ie], xs, ws, dens, om, lo, hi, ref)
    out = {k: r[k] for k in ("M1", "M2", "M3", "M4", "M5")}
    out["tdse_asym"] = ref["asym"]
    P, Q = r["P2"], ref["P2"]
    c = 0.5 * (np.sqrt(P) - np.sqrt(Q)) ** 2
    Eg = E[ie][(E[ie] >= lo) & (E[ie] <= hi)]
    out["hellinger2_share_axis"] = float((c[:, 0].sum() + c[:, -1].sum()) / c.sum())
    out["hellinger2_share_above_0p3"] = float(c[Eg > 0.3].sum() / c.sum())
    out["yield_above_0p3"] = {"orbits": float(P[Eg > 0.3].sum()), "tdse": float(Q[Eg > 0.3].sum())}
    return out


def part_caustics() -> dict:
    from ultrafastq.strong_field.orbits import Sin2Pulse, coulomb_quantum_orbits
    ref = json.loads((PKG / "full_tail_tdse.json").read_text(encoding="utf-8"))
    p5 = _shipped("engines/orbits_tdse3d.json")
    h = _shipped("engines/orbits.json")["hydrogen"]
    P = Sin2Pulse(float(np.sqrt(I_H / AU_I)), OMEGA, N_CYC)
    E = np.asarray(p5["energies"], float)
    x = np.asarray(p5["cos_theta"], float)
    ie, ia = np.asarray(h["ie"], int), np.asarray(h["ia"], int)
    EE, TT = np.meshgrid(E[ie], np.arccos(x[ia]), indexing="ij")
    p = np.sqrt(2 * EE)
    pz, px = p * np.cos(TT), p * np.sin(TT)
    shipped = np.asarray(h["models"]["cqsfa_full"]["M_re"]) + 1j * np.asarray(h["models"]["cqsfa_full"]["M_im"])
    out = {"setup": "hydrogen, the pulse of the Coulomb-orbit study; the shipped study's orbits (40 x 48 forward grid per half-cycle family, Newton to "
                    "1e-9) on its 336 final momenta; the uniform sum at the folds (coulomb_quantum_orbits(caustics='uniform', "
                    "pair_cells=3)); measures of cell coulomb-orbits-sfa-identity against the full-tail reference (l_max 60) and the run with the tail "
                    "cut at 40 a.u.", "variants": {}}
    for cut in (1.0, 0.5, 0.25):
        t0 = time.time()
        cq = coulomb_quantum_orbits(P, 0.5, pz, px, potential=1.0, n_t0=40, n_pperp=48, r_min_cut=cut, caustics="uniform")
        secs = time.time() - t0
        J, tg, fam, typ = cq["J3D"], cq["target"], cq["family"], cq["type"]
        groups = {}
        for i in range(tg.size):
            groups.setdefault((int(tg[i]), int(fam[i]), int(typ[i])), []).append(i)
        mixed = [g for g in groups.values() if len(g) > 1 and (J[g] > 0).any() and (J[g] < 0).any()]
        row = {"r_min_cut": cut, "seconds": secs, "n_orbits": int(tg.size), "n_pairs": len(cq["caustic_pairs"]),
               "min_abs_J": float(np.min(np.abs(J))), "groups_with_both_signs_of_J": len(mixed),
               "uniform_change_max": float(np.max(np.abs(cq["M"] - cq["M_spa"])) / np.max(np.abs(cq["M_spa"]))),
               "full_tail_uniform": _measures(ref, h, cq["M"]), "full_tail_spa": _measures(ref, h, cq["M_spa"]),
               "p5_uniform": _measures(p5, h, cq["M"])}
        if cut == 1.0:
            row["equals_the_shipped_map"] = float(np.max(np.abs(cq["M_spa"] - shipped)) / np.max(np.abs(shipped)))
        if mixed:
            dt = [abs(float(np.real(cq["t_s"][g[0]] - cq["t_s"][g[1]]))) for g in mixed if len(g) == 2]
            jr = [float(min(abs(J[g[0]]), abs(J[g[1]]))) for g in mixed if len(g) == 2]
            row["mixed_pairs"] = {"start_time_separation": [min(dt), max(dt)] if dt else None, "smaller_abs_J": [min(jr), max(jr)] if jr else None}
        out["variants"][f"cut{cut:g}"] = row
        m = row["full_tail_uniform"]
        print(f"r_min_cut {cut}: {row['n_orbits']} orbits, {row['n_pairs']} fold pairs, min |J| {row['min_abs_J']:.3f}; against the "
              f"full tail M1 {m['M1']:.3f}, asymmetry {m['M3']:.3f} ({m['tdse_asym']:.3f}), M5 {m['M5']:.3f} ({secs:.0f} s)", flush=True)
    return out


# ------------------------------------------------------------------------------------ the expansion routes at fixed field
S5_CASES = ((14.0, 0.015, "r9_5"), (20.0, 0.0105, "s5"), (28.0, 0.015 * 14 / 28, "s5"))


def _s5_exact(a0: float, src: str) -> np.ndarray:
    if src == "r9_5":
        d = json.loads((ROOT / "docs/long_runs/2026-10-15_headroom_replicas/data/raw/r9_5.json").read_text())["a14_r0_s0.json"]["exact"]
    else:
        d = json.loads((ROOT / "docs/long_runs/2026-10-22_converged_plateau/data/raw/s5.json").read_text())[f"a{int(a0)}_s0"]["exact"]
    return np.asarray(d["re"]) + 1j * np.asarray(d["im"])


def _s5_model(a0: float, lam: float, dt: float = 0.05, photon_points=None, absorber_step=None):
    """the exact solution's model; ``absorber_step`` 0.05 scales the per-step mask to a fixed strength per unit time
    (ModelAtom), equal to S5's mask at dt 0.05; None (S5's runs) applies the mask once per step."""
    import ultrafastq.qedhhg as Q
    grid = Q.ElectronGrid(length=120.0, spacing=0.4)
    return Q.SingleModeQED(Q.ModelAtom(grid, coupling=float(lam), absorber_step=absorber_step), alpha0=float(a0), squeezing=0.0,
                           cycles=4.0, dt=dt, photon_points=photon_points)


def part_expansion_routes() -> dict:
    from ultrafastq.qo_core.adapters import QEDSemiclassicalResponse, amplitude_functional, qed_phase_space
    out = {"setup": "the exact solution's model (qedhhg.SingleModeQED: grid 120 a.u. at 0.4 a.u., four cycles, dt 0.05) at the field of alpha0 = 14 "
                    "(the coupling 0.015 x 14/alpha0); orders H3-H9; F(alpha) the semiclassical amplitudes "
                    "(qo_core.adapters.QEDSemiclassicalResponse); W and Q averages by Gauss-Hermite quadrature of the coherent "
                    "state's Wigner and Husimi functions", "cases": {}}
    for a0, lam, src in S5_CASES:
        qed = _s5_model(a0, lam)
        model = QEDSemiclassicalResponse(qed, [3, 5, 7, 9])
        G = amplitude_functional(model, model.field_map(), "harmonic_amplitudes")
        st = qed_phase_space(qed)
        ex = _s5_exact(a0, src)
        t0 = time.time()
        Pv = np.asarray(G(np.array([[a0 + 0j]])))[0]
        row = {"alpha0": a0, "photons": a0**2, "coupling": lam, "field": qed.field_amplitude, "exact_source": src,
               "exact": [ex.real.tolist(), ex.imag.tolist()], "P": [Pv.real.tolist(), Pv.imag.tolist()],
               "P_rel_dev": (np.abs(Pv - ex) / np.abs(ex)).tolist()}
        for n in (12, 16):
            for rep in ("W", "Q"):
                pts, w = st.quadrature(rep, n)
                v = np.asarray(G(np.asarray(pts).reshape(-1, 1)))
                avg = np.tensordot(np.asarray(w), v, axes=1)
                row[f"{rep}{n}"] = [avg.real.tolist(), avg.imag.tolist()]
                row[f"{rep}{n}_rel_dev"] = (np.abs(avg - ex) / np.abs(ex)).tolist()
        row["quadrature_change_12_16"] = {rep: (np.abs((np.asarray(row[f"{rep}16"][0]) + 1j * np.asarray(row[f"{rep}16"][1]))
                                                       - (np.asarray(row[f"{rep}12"][0]) + 1j * np.asarray(row[f"{rep}12"][1])))
                                                / np.abs(ex)).tolist() for rep in ("W", "Q")}
        row["seconds"] = time.time() - t0
        out["cases"][f"a{a0:g}"] = row
        print(f"alpha0 {a0:g}: P {np.round(row['P_rel_dev'], 3)}, W {np.round(row['W16_rel_dev'], 3)}, Q {np.round(row['Q16_rel_dev'], 3)} "
              f"({row['seconds']:.0f} s)", flush=True)
    return out


def _exact_run(a0, lam, dt, photon_points, absorber_step=None) -> dict:
    from ultrafastq.qo_core.adapters import _ft_amplitudes
    qed = _s5_model(a0, lam, dt, photon_points, absorber_step)
    t0 = time.time()
    ex = qed.propagate(keep_state=True)
    amp = np.asarray(_ft_amplitudes(np.asarray(ex["t"]), np.asarray(ex["dipole"]), qed.omega, [3, 5, 7, 9], 1.0))
    return {"re": amp.real.tolist(), "im": amp.imag.tolist(), "photon_points": int(qed.photon_grid()["n"]), "dt": dt,
            "norm": float(ex["norm"]), "seconds": time.time() - t0}


def _p_route(a0: float, lam: float, dt: float, absorber_step=None) -> np.ndarray:
    """The P route, F(alpha0): the semiclassical amplitudes at the coherent amplitude (the exact solution's model at the
    step dt)."""
    from ultrafastq.qo_core.adapters import QEDSemiclassicalResponse, amplitude_functional
    qed = _s5_model(a0, lam, dt, absorber_step=absorber_step)
    model = QEDSemiclassicalResponse(qed, [3, 5, 7, 9])
    return np.asarray(amplitude_functional(model, model.field_map(), "harmonic_amplitudes")(np.array([[a0 + 0j]])))[0]


def part_expansion_exact_partners(ingest=None) -> dict:
    """The exact solution's partners, each against the stored exact amplitudes of the same setting: half the time step
    at 784 and 196 photons (the headroom and replica runs' alpha0 = 14) with the absorber of fixed strength per unit
    time (ModelAtom.absorber_step 0.05, equal to S5's per-step mask at dt 0.05), twice the photon points at 784, and
    half the step with S5's mask applied once per step (twice the absorption: S5's runs do not converge in the step with
    it). And the P route's own partners (seconds): F(alpha0) at half and a quarter of the step with either absorber, for
    the three photon numbers."""
    out = {"partners": {}, "p_route_partners": {}}
    for a0, lam, _ in S5_CASES:
        base = _p_route(a0, lam, 0.05)
        row = {"alpha0": a0, "photons": a0**2, "coupling": lam, "P_dt0.05": [base.real.tolist(), base.imag.tolist()]}
        for conv, ast in (("per_step_mask", None), ("fixed_absorber", 0.05)):
            for f in (0.5, 0.25):
                v = _p_route(a0, lam, 0.05 * f, ast)
                row[f"{conv}_dt_factor_{f:g}"] = [v.real.tolist(), v.imag.tolist()]
                row[f"{conv}_rel_change_dt_factor_{f:g}"] = (np.abs(v - base) / np.abs(base)).tolist()
        out["p_route_partners"][f"a{a0:g}"] = row
        print(f"P route at alpha0 {a0:g}: dt/2 per-step mask {np.round(row['per_step_mask_rel_change_dt_factor_0.5'], 4)}, "
              f"fixed absorber {np.round(row['fixed_absorber_rel_change_dt_factor_0.5'], 5)}", flush=True)
    lam28 = 0.015 * 14 / 28
    cases = (("a28_dt_half", 28.0, lam28, 0.5, 1, "s5", "exact_a28_dt2_cap.json", 0.05),
             ("a14_dt_half", 14.0, 0.015, 0.5, 1, "r9_5", "exact_a14_dt2_cap.json", 0.05),
             ("a28_photon_points_double", 28.0, lam28, 1.0, 2, "s5", "exact_a28_pp2.json", None),
             ("a28_dt_half_per_step_mask", 28.0, lam28, 0.5, 1, "s5", "exact_a28_dt2.json", None),
             ("a14_dt_half_per_step_mask", 14.0, 0.015, 0.5, 1, "r9_5", "exact_a14_dt2.json", None))
    for name, a0, lam, dtf, ppf, src, f, ast in cases:
        base_pts = int(_s5_model(a0, lam).photon_grid()["n"])
        pts = base_pts * ppf if ppf != 1 else None
        if ingest:
            d = json.loads((Path(ingest) / f).read_text())
            if abs(d["alpha0"] - a0) > 0 or abs(d["coupling"] - lam) > 1e-15 or abs(d["dt_factor"] - dtf) > 1e-15 or \
                    d["photon_points"] != (pts or base_pts) or d.get("absorber_step") != ast:
                raise SystemExit(f"{f}: not the partner's settings")
            r = {"re": d["re"], "im": d["im"], "photon_points": d["photon_points"], "dt": 0.05 * dtf, "norm": d["norm"], "seconds": d["seconds"],
                 "source": f"ingested: {f}"}
        else:
            r = _exact_run(a0, lam, 0.05 * dtf, pts, ast)
        ex = _s5_exact(a0, src)
        a = np.asarray(r["re"]) + 1j * np.asarray(r["im"])
        r.update(alpha0=a0, photons=a0**2, coupling=lam, absorber_step=ast, base={"dt": 0.05, "photon_points": base_pts})
        r["rel_change_from_the_base"] = (np.abs(a - ex) / np.abs(ex)).tolist()
        out["partners"][name] = r
        print(f"{name}: relative change at H3-H9 {np.round(r['rel_change_from_the_base'], 5)}", flush=True)
    return out


# -------------------------------------------------------------------------------------------------- sources from tables
RZT_JET = dict(I_peak_wcm2=2e14, w0=30e-6, jet_length=50e-6, pressure_bar=0.001, driver="gaussian", n_r=24, n_z=2, n_t=97,
               pts_per_cycle=160)
RZT_ORDERS = np.arange(11, 42, 2)


def part_rzt_table() -> dict:
    import math as _m

    from ultrafastq.media.response_table import ResponseTable, focal_average, interpolation_error, sfa_response
    from ultrafastq.propagation.rzt import gaussian_table_response, macroscopic_hhg_rzt
    out = {"jet": {k: (v if not isinstance(v, float) else float(v)) for k, v in RZT_JET.items()}, "orders": RZT_ORDERS.tolist()}
    t0 = time.time()
    direct = macroscopic_hhg_rzt(**RZT_JET, orders=RZT_ORDERS, trajectories="short")
    old = macroscopic_hhg_rzt(**RZT_JET, orders=RZT_ORDERS, trajectories="short", source_read="interp")
    out["direct"] = {"yield": direct["yield"].tolist(), "points": int(direct["n_sfa_runs"]), "seconds": time.time() - t0}
    out["interp_over_exact"] = (old["yield"] / direct["yield"]).tolist()
    S_old, S_new = np.asarray(old["sources"]), np.asarray(direct["sources"])
    m = np.abs(S_new) > 0
    out["source_amplitude_ratio_interp_over_exact"] = [float(np.min(np.abs(S_old[m] / S_new[m]))), float(np.max(np.abs(S_old[m] / S_new[m])))]
    print(f"rzt direct ({out['direct']['points']} points): interp/exact yields {np.min(out['interp_over_exact']):.3f}-"
          f"{np.max(out['interp_over_exact']):.3f}", flush=True)
    resp = gaussian_table_response(Ip=0.5792, rate_model="ppt_p", pulse_fwhm=7.8e-15, pts_per_cycle=160, n_t=97, trajectories="short")
    out["tables"] = {}
    for nI in (33, 65):
        t0 = time.time()
        tab = ResponseTable.build(resp, np.geomspace(5e12, 2e14, nI), ceps=np.arange(16) * _m.pi / 8, wavelengths=(800.0,),
                                  orders=RZT_ORDERS)
        err = interpolation_error(tab)
        tt = macroscopic_hhg_rzt(**RZT_JET, orders=RZT_ORDERS, sources="table", table=tab, table_error=err)
        rel = tt["yield"] / direct["yield"] - 1
        out["tables"][f"I{nI}"] = {"intensities": nI, "ceps": 16, "yield": tt["yield"].tolist(), "relative": rel.tolist(),
                                    "estimate": (tt["yield_error"] / direct["yield"]).tolist(), "seconds": time.time() - t0}
        print(f"table {nI} x 16: yields within {np.max(np.abs(rel)):.4f} of the direct sources ({time.time() - t0:.0f} s)", flush=True)
    # 32 phases (the near-threshold orders' error with 16 was the interpolation in the phase)
    t0 = time.time()
    tab = ResponseTable.build(resp, np.geomspace(5e12, 2e14, 65), ceps=np.arange(32) * _m.pi / 16, wavelengths=(800.0,),
                              orders=RZT_ORDERS)
    err = interpolation_error(tab)
    tt = macroscopic_hhg_rzt(**RZT_JET, orders=RZT_ORDERS, sources="table", table=tab, table_error=err)
    rel = tt["yield"] / direct["yield"] - 1
    out["tables"]["I65_c32"] = {"intensities": 65, "ceps": 32, "yield": tt["yield"].tolist(), "relative": rel.tolist(),
                                "estimate": (tt["yield_error"] / direct["yield"]).tolist(), "seconds": time.time() - t0}
    print(f"table 65 x 32: yields within {np.max(np.abs(rel)):.4f} of the direct sources ({time.time() - t0:.0f} s)", flush=True)
    a, b = (np.asarray(out["tables"][k]["yield"]) for k in ("I33", "I65"))
    out["table_convergence"] = (np.abs(a / b - 1)).tolist()
    out["difference"] = float(np.max(np.abs(out["tables"]["I65_c32"]["relative"])))
    out["tolerance"] = 0.05
    # the 3D table of the TDCIS, UPPE and orbit runs in a thin target, against the SFA table on the same nodes
    z = np.load(ROOT / "docs/long_runs/2026-10-22_tdcis_uppe_orbits/data/raw/pb7.npz", allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    I7 = tuple(float(f"{x:.6e}") for x in np.geomspace(1.0e14, 4.0e14, 24))
    ce7 = [k * _m.pi / 4 for k in range(4)]
    orders7 = tuple(range(3, 62, 2))
    base = {}
    for I in I7:
        for c in ce7:
            n = f"node_I{I:.3e}_c{c:.4f}_base"
            base[(I, round(c, 10))] = (np.asarray(z[n + "__axis_odd"], float), np.asarray(z[n + "__D_odd"], complex),
                                       {"depletion": float(meta[n]["depletion"])})

    def look(intensity, cep, wavelength):
        i = int(np.argmin(np.abs(np.array(I7) - intensity)))
        c, sign = float(cep), 1.0
        if c >= _m.pi - 1e-9:
            c, sign = c - _m.pi, -1.0
        ax, D, ex = base[(I7[i], round(c, 10))]
        return ax, sign * D, ex
    full_ceps = tuple(ce7) + tuple(c + _m.pi for c in ce7)
    t3d = ResponseTable.build(look, I7, ceps=full_ceps, wavelengths=(800.0,), orders=orders7, model="TDSEAtom3D")
    t0 = time.time()
    tsfa = ResponseTable.build(sfa_response(0.5, 8.0, pts_per_cycle=220, matrix_element="hydrogenic", rate_model="adk", depletion=True),
                               I7, ceps=full_ceps, wavelengths=(800.0,), orders=orders7, model="SFA (the comparison of the TDCIS, UPPE and orbit runs)")
    rows = {}
    for peak in (2e14, 3e14, 4e14):
        f3 = focal_average(t3d, peak, "thin", 24, cep=0.0, i_min_fraction=0.25)
        fs = focal_average(tsfa, peak, "thin", 24, cep=0.0, i_min_fraction=0.25)
        y3, ys = np.asarray(f3["yield"]), np.asarray(fs["yield"])
        db = 10 * np.log10(np.maximum(y3, 1e-300) / np.maximum(ys, 1e-300))
        q = np.asarray(t3d.orders)
        band = (q >= 11) & (q <= 51) & (y3 > 0) & (ys > 0)
        off = float(np.mean(db[band]))
        rows[f"{peak:.1e}"] = {"rms_db_after_mean": float(np.sqrt(np.mean((db[band] - off) ** 2))), "mean_offset_db": off,
                               "orders": q[band].tolist(), "db": db[band].tolist(), "below_fraction": f3["below_fraction"]}
        print(f"thin target of the 3D response table at {peak:.1e} W/cm^2: 3D against SFA {rows[f'{peak:.1e}']['rms_db_after_mean']:.2f} dB rms "
              f"(H11-H51, mean offset removed)", flush=True)
    out["pb7_thin_target"] = {"rows": rows, "sfa_table_seconds": time.time() - t0,
                              "setup": "hydrogen, 800 nm, 8-cycle sin^2 pulses, CEP 0; the thin target's focal shells from 0.25 of "
                                       "the peak (focal_average, 24 shells); the 3D table of the TDCIS, UPPE and orbit runs (24 intensities 1-4e14 W/cm^2, "
                                       "8 phases by the inversion identity) against the SFA table of the same nodes (hydrogenic "
                                       "dipole, ADK depletion, 220 samples per cycle)"}
    return out


# ---------------------------------------------------- the headroom runs' (r, z, t) shots under the interpolated reading
R93_W0, R93_JET, ISAT_AR_R7 = 50e-6, 1e-3, 3.138e14


def _reading_factor(I_loc: float, position: float, ppc: int, orders: np.ndarray) -> np.ndarray:
    """|S_interp / S_exact|^2 at the orders for the on-axis point at the jet's centre (z = position z_R): the SFA of
    macroscopic_hhg_rzt's Gaussian driver there (media.GasJet with depletion, ppt_p, the window of 8 T0 at 7.8 fs, its
    97 samples), read with the interpolated reading (the FFT samples interpolated at the orders) and exactly (the windowed
    coefficient at q omega0, time origin at the window's start)."""
    from ultrafastq.media import GasJet
    from ultrafastq.media.response_table import windowed_coefficients
    from ultrafastq.propagation.harmonic_rz import gaussian_driver
    C, AU_TIME, AU_I_WM2 = 299792458.0, 2.4188843265857e-17, 3.50944758e20
    lam = 800e-9
    k1 = 2 * np.pi / lam
    b = k1 * R93_W0**2
    zR = 0.5 * b
    T0 = 7.8e-15 / (2 * np.sqrt(np.log(2)))
    t = np.linspace(-4 * T0, 4 * T0, 97)
    omega0 = 2 * np.pi * C / lam * AU_TIME
    n_cyc = (t[-1] - t[0]) / (lam / C)
    t_au = (t - t[0]) / AU_TIME
    env = np.sqrt(I_loc * 1e4) * complex(gaussian_driver(np.array([0.0]), position * zR, R93_W0, b)[0]) * np.exp(-t**2 / (2 * T0**2))
    env = env / abs(complex(gaussian_driver(np.array([0.0]), position * zR, R93_W0, b)[0])) / np.sqrt(AU_I_WM2)

    def fn(tt, env=env):
        tt = np.asarray(tt, float)
        e = np.interp(tt, t_au, env.real) + 1j * np.interp(tt, t_au, env.imag)
        return np.real(e * np.exp(-1j * omega0 * tt))
    med = GasJet(Ip=0.5792, depletion=True, rate_model="ppt_p")
    res = med.response(float(np.sqrt(I_loc / 3.50944758e16)), omega0, n_cycles=n_cyc, pts_per_cycle=int(ppc), field_fn=fn)
    h = np.asarray(res["harmonics"])
    a = np.conj(np.asarray(res["amplitude"]))
    old = np.interp(orders, h, a.real) + 1j * np.interp(orders, h, a.imag)
    new = windowed_coefficients(np.asarray(res["t"], float), np.real(np.asarray(res["dipole"])), omega0, orders.astype(float),
                                t_center=0.0, kind="dipole")
    return np.abs(old) ** 2 / np.maximum(np.abs(new) ** 2, 1e-300)


def part_rzt_exact_reading() -> dict:
    from ultrafastq.propagation.macroscopic_bsv import plateau_ends
    runs = json.loads((ROOT / "docs/long_runs/2026-10-15_headroom_replicas/data/raw/r9_3.json").read_text())
    r7 = json.loads((ROOT / "docs/long_runs/2026-10-09_native_tdse3d/data/derived.json").read_text())["r7_12"]
    t0 = time.time()

    def end(o, y, mean):
        o, y = np.asarray(o, float), np.asarray(y, float)
        return float(plateau_ends(o, y, mean, Ip=0.5792, omega=0.057)[25.0]) if np.any(y > 0) else float("nan")
    fac, cache = {}, {}
    for name, r in sorted(runs.items()):
        if r["below_threshold"] or not r["orders"]:
            continue
        o = np.asarray(r["orders"], float)
        I_loc = float(r["intensity"]) / (1 + float(r["position"]) ** 2)
        key = (round(I_loc / 1e9), float(r["position"]), int(r["pts_per_cycle"]), tuple(o))
        if key not in cache:
            cache[key] = _reading_factor(I_loc, float(r["position"]), int(r["pts_per_cycle"]), o)
        fac[name] = cache[key]
    shots = sorted((k for k, r in runs.items() if r["kind"] == "bsv"), key=lambda k: runs[k]["node"])
    grid = np.array(sorted({float(o) for k in shots for o in runs[k]["orders"]}))
    w = np.array([runs[k]["weight"] for k in shots], float)

    def ens(corrected: bool):
        Y = []
        for k in shots:
            r = runs[k]
            if not r["orders"]:
                Y.append(np.zeros_like(grid))
                continue
            y = np.asarray(r["yield"], float) / (fac[k] if corrected and k in fac else 1.0)
            Y.append(np.interp(grid, np.asarray(r["orders"], float), y, left=0.0, right=0.0))
        Y = np.array(Y)
        m = w @ Y / w.sum()
        rng = np.random.default_rng(1)
        reps = []
        for _ in range(200):
            i = rng.integers(0, len(w), len(w))
            v = end(grid, w[i] @ Y[i] / w[i].sum(), 0.5 * ISAT_AR_R7)
            if np.isfinite(v):
                reps.append(v)
        return {"end": end(grid, m, 0.5 * ISAT_AR_R7), "end_16_84": [float(np.percentile(reps, 16)), float(np.percentile(reps, 84))],
                "yield": m.tolist()}
    stored, corr = ens(False), ens(True)
    peak = float(r7["bsv"]["end_peak_model"])
    coh = []
    pm = {(round(c["intensity"] / 1e9), c["pressure_bar"], c["position_zR"]): c["end_peak_model"] for c in r7["coherent"]}
    for k, r in sorted(runs.items()):
        if r["kind"] != "coherent":
            continue
        e0 = end(r["orders"], r["yield"], r["intensity"])
        e1 = end(r["orders"], np.asarray(r["yield"], float) / fac[k], r["intensity"]) if k in fac else float("nan")
        p = pm.get((round(r["intensity"] / 1e9), r["pressure"], r["position"]))
        coh.append({"intensity": r["intensity"], "pressure": r["pressure"], "position": r["position"], "end_stored": e0, "end_corrected": e1,
                    "end_peak_model": p})
    dc = [abs(c["end_corrected"] - c["end_peak_model"]) for c in coh if c["end_peak_model"] is not None and np.isfinite(c["end_corrected"])]
    ds = [abs(c["end_stored"] - c["end_peak_model"]) for c in coh if c["end_peak_model"] is not None and np.isfinite(c["end_stored"])]
    allf = np.concatenate([v for v in fac.values()])
    out = {"setup": "the headroom and replica runs' shots (docs/long_runs/2026-10-15_headroom_replicas/data/raw/r9_3.json); the factor per order |S_interp/S_exact|^2 of each shot at the "
                    "on-axis point of the jet's centre (local peak intensity I/(1 + position^2), the Gaussian pulse of the (r, z, t) level, "
                    "the shot's own samples per cycle), the stored yields divided by it; the ends as docs/long_runs/2026-10-15_headroom_replicas/analysis.py (plateau_ends, "
                    "-25 dB, the union of the shots' orders, the mean 0.5 I_sat)",
           "factor_range": [float(allf.min()), float(allf.max())], "factor_median": float(np.median(allf)), "points": len(cache),
           "bsv": {"stored": {k: v for k, v in stored.items() if k != "yield"}, "corrected": {k: v for k, v in corr.items() if k != "yield"},
                   "peak_model_end": peak, "difference_stored": stored["end"] - peak, "difference_corrected": corr["end"] - peak,
                   "orders": grid.tolist(), "yield_stored": stored["yield"], "yield_corrected": corr["yield"]},
           "coherent": coh, "coherent_max_abs_difference": {"stored": max(ds) if ds else None, "corrected": max(dc) if dc else None},
           "seconds": time.time() - t0,
           "caveat": "one point per shot stands for the jet: the factor depends on the emission time of each point (the phase turned between "
                     "two FFT samples), so the corrected yields are an estimate; the xenon, RMT and absorber runs rerun the shots"}
    print(f"the headroom and replica shots with the exact reading (estimate): BSV end H{corr['end']:.1f} [{corr['end_16_84'][0]:.0f}, {corr['end_16_84'][1]:.0f}] "
          f"(stored H{stored['end']:.1f}), the peak model H{peak:.0f}; coherent max |difference| {out['coherent_max_abs_difference']} "
          f"({len(cache)} points, {time.time() - t0:.0f} s)", flush=True)
    return out


# ================================================================================ the molecular and uncertainty engines
def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def _clean(obj):
    """numpy scalars and arrays to Python types, recursively (for json)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if math.isfinite(x) else None
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    return obj


def part_field_object() -> dict:
    """The field object's round trips (drivers, phase-space and multimode Gaussian states, spectra, SI units, temporal
    modes) and its propagation along exact and tangent maps (the UPPE in argon); the largest deviations."""
    from ultrafastq.drivers.sources import BSVDriver, CoherentDriver, ThermalDriver
    from ultrafastq.fields import FieldObject, from_driver, from_mode_state
    from ultrafastq.phasespace import GaussianState, from_quadratures, squeezed_vacuum
    from ultrafastq.propagation.driver_rzt import Gas
    from ultrafastq.propagation.uppe import BORZSONYI_DENSITY
    om, E0 = 0.057, 0.05
    out: dict = {"drivers": {}}
    for name, drv in (("coherent", CoherentDriver()), ("thermal", ThermalDriver()), ("bsv", BSVDriver(n_modes=3))):
        st = drv.phase_space(E0, om, n_cycles=4.0, nbar=1e6, cep=0.3)
        fo = from_driver(drv, E0, om, n_t=1501, n_cycles=4.0, nbar=1e6, cep=0.3)
        back = fo.phase_space()
        a = st.sample("W", 4, rng=np.random.default_rng(1))
        field_dev = max(_rel(fo.field(x), st.field_map.field_fn(x)(fo.t)) for x in a)
        out["drivers"][name] = {"state": max(_rel(back.mu, st.mu) if np.any(st.mu) else float(np.max(np.abs(back.mu))),
                                             _rel(back.N, st.N), _rel(back.Mm, st.Mm) if np.any(st.Mm) else float(np.max(np.abs(back.Mm)))),
                                "field": field_dev}
    fo = from_driver(BSVDriver(n_modes=4), E0, om, n_t=801, n_cycles=4.0, nbar=1e4)
    mg = fo.to_multimode_gaussian()
    g = from_quadratures(mg.mean, mg.cov)
    vac = np.sum((fo.eps[:, None] * fo.envelopes) ** 2, axis=0)
    out["multimode"] = {"state": max(_rel(g.N, fo.state.N), _rel(g.Mm, fo.state.Mm)),
                        "vacuum_share": _rel(fo.variance("W") - fo.variance("P"), vac)}
    t = np.linspace(-200.0, 600.0, 2048)
    env = np.exp(-((t - 200.0) / 60.0) ** 2)
    sq = squeezed_vacuum(0.7)
    st = GaussianState(np.array([30.0 + 5.0j]), sq.N, sq.Mm)
    f1 = from_mode_state(t, st, env[None, :], [1e-3], om, cep=0.4)
    _, s = f1.spectrum()
    si = FieldObject.from_si(f1.to_si())
    out["spectra_units_modes"] = {"spectrum": _rel(f1.field_from_spectrum(s), f1.carrier), "si": _rel(si.carrier, f1.carrier),
                                  "mode_spec": _rel(FieldObject.from_mode_spec(f1.mode_spec(), t, st, om, cep=0.4).patterns, f1.patterns)}
    t2 = np.linspace(0.0, 800.0, 512)
    st2 = GaussianState(np.array([100.0]), np.array([[0.2]]), np.array([[0.1]]))
    f2 = from_mode_state(t2, st2, (np.sin(np.pi * t2 / 800.0) ** 2)[None, :], [5e-4], om)
    phase = np.exp(1j * 40.0 * f2.frequencies ** 2)

    def disperse(e):
        _, sp_ = f2.spectrum(e)
        return f2.field_from_spectrum(sp_ * phase)
    lin, tan = f2.propagate(disperse, linear=True), f2.propagate(disperse, linear=False)
    D = np.array([disperse(e) for e in np.eye(t2.size)]).T
    out["propagation"] = {"tangent_vs_linear": _rel(tan.patterns, lin.patterns),
                          "covariance": _rel(lin.covariance("W"), D @ f2.covariance("W") @ D.T)}
    t3 = np.linspace(-300.0, 1100.0, 2048)
    env3 = np.where((t3 > 0) & (t3 < 800.0), np.sin(np.pi * np.clip(t3, 0, 800.0) / 800.0) ** 2, 0.0)
    f3 = from_mode_state(t3, GaussianState(np.array([1e3]), np.array([[3.0]]), np.array([[1.0]])), env3[None, :], [2e-5], om)
    gas = Gas(n2=0.0, rho_nt=BORZSONYI_DENSITY, plasma=False, losses=False)
    o3 = f3.propagate_uppe(1e-3, gas, species="Ar", kerr=False, ionization=False, rtol=1e-10)
    t3b = f3.propagate_uppe(1e-3, gas, linear=False, species="Ar", kerr=False, ionization=False, rtol=1e-10)
    out["uppe"] = {"tangent_vs_linear": _rel(t3b.patterns, o3.patterns),
                   "energy": float(abs(np.sum(o3.carrier ** 2) / np.sum(f3.carrier ** 2) - 1))}
    return out


def part_emulators() -> dict:
    """Polynomial chaos against the Ishigami function's closed-form Sobol indices; emulated averages over CEP (periodic)
    and peak intensity against dense quadratures (PCE and GP); co-kriging of the 1D TDSE's ionization (expensive) on its
    ADK yield (cheap) against the TDSE's own average over an intensity distribution."""
    from ultrafastq.media.tdse1d import TDSEAtom1D
    from ultrafastq.uq.emulators import (
        ISHIGAMI_SOBOL,
        CoKriging,
        GaussianProcess,
        Input,
        PolynomialChaos,
        emulated_average,
        ishigami,
        latin_hypercube,
        saltelli_sobol,
    )
    out: dict = {}
    rng = np.random.default_rng(3)
    ins = [Input("uniform", -math.pi, math.pi, f"x{i}") for i in range(3)]
    X = latin_hypercube(ins, 1200, rng)
    pc = PolynomialChaos(ins, 14).fit(X, ishigami(X))
    s = pc.sobol()
    mc = saltelli_sobol(ishigami, ins, 20000, rng)
    out["ishigami"] = {"first": [float(x) for x in s["first"]], "total": [float(x) for x in s["total"]],
                       "first_exact": [float(x) for x in ISHIGAMI_SOBOL["first"]], "total_exact": [float(x) for x in ISHIGAMI_SOBOL["total"]],
                       "mean": float(pc.mean), "mean_exact": float(ISHIGAMI_SOBOL["mean"]), "variance": float(pc.variance),
                       "variance_exact": float(ISHIGAMI_SOBOL["variance"]), "loo": float(pc.loo_relative),
                       "saltelli_first": [float(x) for x in mc["first"]], "saltelli_total": [float(x) for x in mc["total"]],
                       "designs": 1200, "degree": 14}
    # a CEP x intensity average: the ADK yield of a two-cycle sin^2 pulse, the intensity lognormal about 1e14 W/cm^2
    from ultrafastq.strong_field.ionization_rates import adk_rate
    w0, nc, Ip = 0.057, 2.0, 0.5
    tt = np.linspace(0.0, 2 * math.pi * nc / w0, 2001)

    def yield_of(X):
        X = np.atleast_2d(X)
        out_ = np.empty(X.shape[0])
        for i, (lnI, cep) in enumerate(X):
            E0 = math.sqrt(1e14 * math.exp(lnI) / 3.50944758e16)
            F = np.abs(E0 * np.sin(math.pi * tt / tt[-1]) ** 2 * np.cos(w0 * tt + cep))
            out_[i] = 1 - math.exp(-float(np.trapezoid(adk_rate(np.maximum(F, 1e-6), Ip), tt)))
        return out_
    ins2 = [Input("normal", 0.0, 0.1, "ln I/I0"), Input("periodic", 0.0, 2 * math.pi, "cep")]
    xg, wg = np.polynomial.hermite_e.hermegauss(24)
    cg = np.linspace(0.0, 2 * math.pi, 32, endpoint=False)
    XX = np.array([[0.1 * a, c] for a in xg for c in cg])
    direct = float(np.sum(yield_of(XX).reshape(24, 32).mean(axis=1) * wg) / math.sqrt(2 * math.pi))
    out["cep_intensity"] = {"direct": direct, "nodes_direct": int(XX.shape[0]), "methods": {}}
    for meth in ("pce", "gp"):
        uv, det = emulated_average(yield_of, ins2, [16, 32, 64], method=meth, degree=6, seed=1)
        out["cep_intensity"]["methods"][meth] = {"value": float(uv.value), "error": float(uv.error),
                                                 "designs": _clean(det["designs"])}
    # co-kriging: the 1D TDSE's ionization (expensive) on the ADK yield (cheap), over the peak intensity 0.5-1.5e14
    atom = TDSEAtom1D()
    ins1 = [Input("uniform", 0.5, 1.5, "I/1e14")]

    def hi(X):
        return np.array([atom.response(math.sqrt(1e14 * x / 3.50944758e16), w0, 4.0, pts_per_cycle=200)["ionization_fraction"]
                         for x in np.atleast_2d(X)[:, 0]])

    def lo(X):
        return np.array([yield_of(np.array([[math.log(x), 0.0]]))[0] for x in np.atleast_2d(X)[:, 0]])
    Xl = latin_hypercube(ins1, 24, np.random.default_rng(5))
    Xh = latin_hypercube(ins1, 6, np.random.default_rng(6))
    ck = CoKriging(ins1).fit(Xl, lo(Xl), Xh, hi(Xh))
    nodes, wq = np.polynomial.legendre.leggauss(12)
    nodes = 1.0 + 0.5 * nodes
    wq = 0.5 * wq
    v, e = ck.integral(nodes[:, None], wq)
    gp = GaussianProcess(ins1).fit(Xh, hi(Xh))
    v2, e2 = gp.integral(nodes[:, None], wq)
    ref = float(wq @ hi(nodes[:, None]))
    from scipy.integrate import simpson
    xs = np.linspace(0.5, 1.5, 41)
    dense = float(simpson(hi(xs[:, None]), x=xs))                        # the staircase of channel closings resolved
    out["cokriging"] = {"rho": float(ck.rho), "value": float(v), "error": float(e), "hi_only": float(v2), "hi_only_error": float(e2),
                        "direct": ref, "direct_dense": dense, "n_lo": 24, "n_hi": 6, "nodes_direct": 12, "nodes_dense": 41}
    return _clean(out)


def part_retrieval() -> dict:
    """Synthetic RABBITT, streaking and ATA data recovered within their posterior widths (MAP with the Laplace
    covariance; z = (estimate - truth)/std), the linear-Gaussian identity (Tikhonov is the posterior mean), the
    amortized posterior against the MAP on held-out data."""
    import jax
    import jax.numpy as jnp

    from ultrafastq.analysis.retrieval import (
        AmortizedGaussian,
        InverseProblem,
        ata_model,
        linear_gaussian_posterior,
        rabbitt_sidebands_model,
        recovery,
        streaking_spectrogram_model,
    )
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(7)
    out: dict = {}
    w = 0.057
    tau = np.linspace(-60, 60, 41)
    orders = [12, 14, 16, 18, 20, 22, 24]
    truth = np.array([3.0, 1.2, 1.0, 0.6])
    data = rabbitt_sidebands_model(truth, tau, orders, w) + 0.03 * rng.standard_normal((len(orders), tau.size))
    pb = InverseProblem(lambda th: rabbitt_sidebands_model(th, tau, orders, w), data, 0.03, prior_mean=[0, 0, 1, 0.5],
                        prior_std=[50, 10, 1, 1], names=["t0", "gdd", "a", "c"])
    est = pb.map([0.0, 0.0, 0.9, 0.5])
    rec = recovery(truth, est)
    out["rabbitt"] = {"truth": truth.tolist(), "theta": [float(x) for x in est["theta"]], "std": [float(x) for x in est["std"]],
                      "z": [float(x) for x in rec["z"]], "chi2_dof": float(est["chi2"] / est["dof"])}
    p = np.linspace(0.8, 2.4, 48)
    tauS = np.linspace(-80, 80, 33)
    truthS = np.array([0.25, 6.0, 0.5, 2.0, 3.0])

    def fS(th):
        return streaking_spectrogram_model(jnp.asarray(th), p, tauS)
    dataS = np.asarray(fS(truthS)) + 0.01 * rng.standard_normal((p.size, tauS.size))
    jacS = jax.jit(jax.jacfwd(lambda th: streaking_spectrogram_model(th, p, tauS).ravel()))
    pbS = InverseProblem(lambda th: np.asarray(fS(th)), dataS, 0.01, prior_mean=[0.25, 6.0, 0.0, 2.0, 0.0],
                         prior_std=[0.1, 3.0, 1.0, 0.3, 20.0], jacobian=lambda th: np.asarray(jacS(jnp.asarray(th))),
                         names=["A0", "s", "beta", "wX", "t0"])
    estS = pbS.map([0.22, 5.0, 0.2, 1.95, 0.0])
    recS = recovery(truthS, estS)
    out["streaking"] = {"truth": truthS.tolist(), "theta": [float(x) for x in estS["theta"]], "std": [float(x) for x in estS["std"]],
                        "z": [float(x) for x in recS["z"]], "chi2_dof": float(estS["chi2"] / estS["dof"])}
    om = np.linspace(0.75, 0.81, 61)
    tauA = np.linspace(20, 400, 12)
    truthA = np.array([0.7797, 0.004, 0.6, 0.2, 1.0])
    cleanA = ata_model(truthA, om, tauA)
    sigA = 0.02 * float(np.max(np.abs(cleanA)))
    dataA = cleanA + sigA * rng.standard_normal(cleanA.shape)
    pbA = InverseProblem(lambda th: ata_model(th, om, tauA), dataA, sigA, prior_mean=[0.78, 0.004, 0.5, 0.2, 1.0],
                         prior_std=[0.01, 0.003, 1.0, 0.3, 1.0], names=["wr", "g", "dphi", "eta", "A"])
    estA = pbA.map([0.7795, 0.005, 0.4, 0.15, 0.9])
    recA = recovery(truthA, estA)
    out["ata"] = {"truth": truthA.tolist(), "theta": [float(x) for x in estA["theta"]], "std": [float(x) for x in estA["std"]],
                  "z": [float(x) for x in recA["z"]], "chi2_dof": float(estA["chi2"] / estA["dof"])}
    # the special case: the linear-Gaussian posterior's mean is Tikhonov's solution
    from ultrafastq.expdata.stochastic_spectroscopy import tikhonov
    A = np.abs(rng.standard_normal((80, 30)))
    xt = np.abs(rng.standard_normal(30))
    b = A @ xt + 0.05 * rng.standard_normal(80)
    lam = 0.7
    post = linear_gaussian_posterior(A, b, 0.05, lam)
    out["p13_identity"] = _rel(post["mean"], tikhonov(A, b, lam))
    # the amortized posterior of the RABBITT model (the 2 omega components and means of the sidebands as features,
    # quadratic): trained on 600 simulated pairs, its 2-sigma intervals against 200 held-out truths
    tau2, ord2 = np.linspace(-60, 60, 21), [14, 16, 18]

    def sim(th):
        return rabbitt_sidebands_model(th, tau2, ord2, w) + 0.05 * rng.standard_normal((3, tau2.size))

    def summ(d):
        F = d @ np.exp(-2j * w * tau2)
        return np.concatenate([np.real(F), np.imag(F), d.mean(axis=1)])
    lo, hi = np.array([-5, -1, 0.8, 0.4]), np.array([5, 1, 1.2, 0.8])
    thetas = lo + (hi - lo) * rng.uniform(size=(600, 4))
    amort = AmortizedGaussian(summ, quadratic=True).fit(thetas, [sim(t) for t in thetas])
    tests = 0.9 * lo + 0.1 * hi + 0.8 * (hi - lo) * rng.uniform(size=(200, 4))
    inside = np.zeros(4)
    for th in tests:
        post = amort.posterior(sim(th))
        inside += np.abs(post["mean"] - th) <= 2 * post["std"]
    out["amortized"] = {"coverage_2sigma": (inside / 200).tolist(), "n_train": 600, "n_test": 200}
    return _clean(out)


def part_supermodes() -> dict:
    """Cells supermodes-gaussian-limit and supermodes-fock-core: the Gaussian limit of the supermode route against
    the symplectic exponential and gaussian_multimode; the Gaussian interaction frame with both supermodes against
    the exact Fock evolution of the degenerate OPA, and with one; positive-P and truncated Wigner at short times;
    TDVP on time-bin chains; the frame's compression at pump amplitude 100."""
    from scipy.linalg import expm

    from ultrafastq.gaussian_multimode.core import MultimodeGaussianState
    from ultrafastq.phasespace import from_quadratures
    from ultrafastq.qhhg import supermodes as SM
    from ultrafastq.tensornet import exact_evolution, mps_from_dense, tdvp_evolve
    out: dict = {"c8": []}
    for seed, M in ((0, 3), (1, 5), (2, 8)):
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
        A = 0.5 * (A + A.conj().T)
        B = 0.3 * (rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M)))
        B = 0.5 * (B + B.T)
        lin = SM.linearize(SM.CubicHamiltonian(A, B), np.zeros(M), [0.0, 0.7])
        U, V = lin["U"][-1], lin["V"][-1]
        T = expm(-1j * 0.7 * np.block([[A, B], [-B.conj(), -A.conj()]]))
        S = SM.symplectic_matrix(U, V)
        Om = np.kron(np.eye(M), np.array([[0, 1], [-1, 0]]))
        g = from_quadratures(*(lambda st: (st.mean, st.cov))(MultimodeGaussianState.vacuum(M).apply_symplectic(S)))
        N, Mm = SM.gaussian_moments(U, V)
        sm = SM.supermodes(U, V)
        out["c8"].append({"modes": M, "bogoliubov": max(float(np.abs(T[:M, :M] - U).max()), float(np.abs(T[:M, M:] - V).max())),
                          "symplectic": float(np.abs(S @ Om @ S.T - Om).max()),
                          "moments_vs_gaussian_multimode": max(float(np.abs(g.N - N).max()), float(np.abs(g.Mm - Mm).max())),
                          "bloch_messiah_residual": float(sm["residual"])})
    H = SM.degenerate_opa(1.0)
    t = np.linspace(0.0, 0.4, 3)
    nm = (40, 28)
    ex = SM.fock_evolve(H, SM.coherent_fock([0.0, 2.0], nm), t, nm, substeps=4)
    ref = SM.lab_moments_from_fock(ex[-1], 2, nm)
    c9 = {"fock_space": list(nm), "pump_amplitude": 2.0, "t": float(t[-1]), "n_signal_exact": float(ref["N"][0, 0].real),
          "n_pump_exact": float(ref["N"][1, 1].real), "n2_signal_exact": float(ref["n2"][0]), "runs": []}
    for K, n_max in ((2, 12), (2, 16), (2, 20), (1, 24)):
        gif = SM.gif_evolve(H, [0.0, 2.0], t, n_principal=K, n_max=n_max, substeps=8)
        m = gif["moments"][-1]
        c9["runs"].append({"supermodes": K, "n_max": n_max, "edge_weight": float(gif["edge_weight"][-1]),
                           "n_signal_rel": float(abs(m["N"][0, 0] - ref["N"][0, 0]) / abs(ref["N"][0, 0])),
                           "n_pump_rel": float(abs(m["N"][1, 1] - ref["N"][1, 1]) / abs(ref["N"][1, 1])),
                           "n2_signal_rel": float(abs(m["n2"][0] - ref["n2"][0]) / ref["n2"][0])})
    out["c9"] = c9
    pp = SM.positive_p_opa(1.0, [0.0, 2.0], t, n_samples=20000, seed=4, n_steps_per_interval=100)
    tw = SM.truncated_wigner(H, [0.0, 2.0], t, n_samples=20000, seed=5)
    n_ex = float(ref["N"][0, 0].real)
    out["phase_space"] = {"positive_p": float(pp["n_signal"][-1]), "positive_p_err": float(pp["n_signal_err"][-1]),
                          "positive_p_finite": float(pp["finite"][-1]), "truncated_wigner": float(tw["n"][-1, 0]), "exact": n_ex}
    ch = SM.time_bin_opa([1.0, 1.4, 0.8, 1.2], 1.0, hop_signal=0.4, hop_pump=0.25, n_max_signal=3, n_max_pump=2)
    tt = np.linspace(0.0, 0.6, 3)
    exs = exact_evolution(ch["mpo"], ch["psi0"].to_dense(), tt, substeps=1)
    res = tdvp_evolve(ch["psi0"], ch["mpo"], tt, n_steps=16, max_bond=None, cutoff=0.0)
    st = mps_from_dense(exs[-1], ch["dims"])
    n_tdvp = [float(res["states"][-1].expect({j: ch["n_signal"]}).real) for j in range(4)]
    n_exact = [float(st.expect({j: ch["n_signal"]}).real) for j in range(4)]
    tr = tdvp_evolve(ch["psi0"], ch["mpo"], tt, n_steps=16, max_bond=3, cutoff=1e-12)
    out["tdvp"] = {"bins": 4, "fidelity_defect": float(abs(abs(np.vdot(res["states"][-1].to_dense(), exs[-1])) ** 2 - 1)),
                   "n_signal_max_dev": float(np.max(np.abs(np.array(n_tdvp) - np.array(n_exact)))),
                   "truncated_max_bond": int(tr["max_bond"]), "truncated_discarded": float(tr["discarded"])}
    out["compression"] = [SM.gif_compression(0.02, a, 1.0, n_max_frame=10) for a in (10.0, 30.0, 100.0)]
    return _clean(out)


def part_maxwell_bloch() -> dict:
    """Cell maxwell-bloch-linear-closure: stochastic Maxwell-Bloch in its linear regime against the two-point
    closure (both variants; the tolerance stated before the runs: |z| < 3.5 at every delay and the mean ratio within 3
    %), g2 = 2 (the cumulant ladder stops at its second rung); one and three emitters against the exact cascaded master
    equation."""
    from ultrafastq.propagation import maxwell_bloch as MB
    out: dict = {"c12": {}}
    tau = np.linspace(0.0, 2.0, 11)
    med = MB.MaxwellBlochMedium(atoms=200.0, gamma=8.0 / 8000.0, gamma_u=1.0, gamma_l=5.0, n_slices=40)
    for variant in MB.VARIANTS:
        r = MB.simulate(med, tau, 16000, variant=variant, seed=13, substeps=8)
        cl = MB.linear_closure(med, tau, variant=variant)
        z = (r["flux"] - cl) / r["flux_err"]
        g2_err = 2 * r["flux2_err"] / r["flux"] ** 2 + 4 * r["flux_err"] / r["flux"]
        out["c12"][variant] = {"z": z.tolist(), "z_max": float(np.max(np.abs(z))), "mean_ratio": float(np.mean(r["flux"][1:] / cl[1:])),
                               "g2": r["g2"].tolist(), "g2_dev_over_err": float(np.max(np.abs(r["g2"] - 2.0) / (g2_err + 1e-300))),
                               "depletion": float(np.max(np.abs(r["pop_u"][:, -1] / np.exp(-tau) - 1))), "trajectories": 16000,
                               "closure": cl.tolist(), "flux": r["flux"].tolist()}
    tau1 = np.linspace(0.0, 2.0, 21)
    ex1 = MB.cascaded_exact(1, 0.3, 1.0, tau1)
    m1 = MB.MaxwellBlochMedium(atoms=1.0, gamma=0.3, gamma_u=1.0, n_slices=1)
    h = MB.simulate(m1, tau1, 40000, variant="hermitian", seed=1, substeps=4)
    p = MB.simulate(m1, tau1, 8000, variant="phenomenological", seed=1, substeps=4)
    out["one_emitter"] = {"hermitian_z_max": float(np.max(np.abs(h["flux"] - ex1["flux"]) / (h["flux_err"] + 1e-300))),
                          "phenomenological_over_exact_at_1": float(p["flux"][10] / ex1["flux"][10])}
    tau3 = np.linspace(0.0, 4.0, 41)
    ex3 = MB.cascaded_exact(3, 0.6, 1.0, tau3)
    m3 = MB.MaxwellBlochMedium(atoms=1.0, gamma=0.6, gamma_u=1.0, n_slices=3)
    r3 = MB.simulate(m3, tau3, 16000, variant="hermitian", seed=3, substeps=4)
    out["three_emitters"] = {"photons_ratio": float(np.trapezoid(r3["flux"], tau3) / np.trapezoid(ex3["flux"], tau3))}
    return _clean(out)


def part_tdcasscf() -> dict:
    """C15 and the TD-CASSCF ladder of helium: the frozen-orbital singles of TD-CASSCF against the TDCIS matrix on the
    same virtual basis (identical to round-off), one orbital against TDHF (the dynamics' difference with the step), the
    energies and static polarizabilities (finite field 0.005) of CAS(2,1) = HF, CAS(2,2), CAS(2,5), CAS(2,9) and
    CAS(2,14) against TDCIS and the exact helium values."""
    from ultrafastq.manybody import TDCIS, hartree_fock
    from ultrafastq.manybody.tdcasscf import (
        HELIUM_EXACT,
        TDCASSCF,
        PartialWaveSpace,
        cis_singles_matrix,
        frozen_singles_run,
        tdhf_pair,
    )

    class _P:
        def __init__(self, E0=0.02, w=0.3, T=20.0):
            self.E0, self.w, self.T = E0, w, T

        def field(self, t):
            t = np.asarray(t, float)
            return np.where((t > 0) & (t < self.T), self.E0 * np.sin(np.pi * t / self.T) ** 2 * np.sin(self.w * t), 0.0)
    out: dict = {}
    he = hartree_fock("He", r_max=20.0)
    L = 2
    cis = TDCIS(he, [(1, 0)], l_max=L, e_cut=3.0, coupling="full")
    sp = PartialWaveSpace(he, L)
    phi0 = np.zeros((L + 1, sp.N))
    phi0[0] = cis.occ_vec[(1, 0)]
    virt = []
    for l in range(L + 1):
        for j in range(cis.U[l].shape[1]):
            f = np.zeros((L + 1, sp.N))
            f[l] = cis.U[l][:, j]
            virt.append(f)
    B = cis_singles_matrix(sp, phi0, np.array(virt))
    H = cis.hamiltonian_matrix()
    Fn = max(float(np.max(np.abs(np.linalg.eigvalsh(he.fock_matrix(l))))) for l in range(L + 1))
    off = B["A"] - H
    np.fill_diagonal(off, 0.0)
    e0 = float(cis.occ_vec[(1, 0)] @ he.fock_matrix(0) @ cis.occ_vec[(1, 0)])
    rq = np.concatenate([np.einsum("ij,ij->j", cis.U[l], he.fock_matrix(l) @ cis.U[l]) - e0 for l in range(L + 1)])
    dim = cis.dim
    Zt = np.array([cis.apply(np.eye(dim, dtype=complex)[k][None, :], 0.0, 1.0)[0] for k in range(dim)]).T
    t = np.arange(0.0, 24.0 + 1e-9, 0.2)
    d1 = cis.run(_P(), t)["dipole"]
    d2 = frozen_singles_run(B, _P(), t)["dipole"]
    out["c15_singles"] = {"dim": int(dim - 1), "fock_norm": Fn, "offdiag_over_fock_norm": float(np.max(np.abs(off)) / Fn),
                          "diag_raw": float(np.max(np.abs(np.diag(B["A"]) - np.diag(H)))),
                          "diag_rayleigh": float(np.max(np.abs(np.diag(B["A"]) - (np.diag(H) - cis.diag[1:] + rq)))),
                          "brillouin": float(np.max(np.abs(B["couple"]))), "z_blocks": max(float(np.max(np.abs(B["Z"] - Zt[1:, 1:]))),
                                                                                         float(np.max(np.abs(B["Z0"] - Zt[1:, 0])))),
                          "energy_vs_hf": float(B["E0"] - he.total_energy), "dynamics": _rel(d2, d1)}
    eng = TDCASSCF(sp, (0,))
    st = eng.ground_state()
    tt = np.arange(0.0, 24.0 + 1e-9, 0.4)
    ref = tdhf_pair(sp, st.orbitals[0], _P(), tt, steps=16)["dipole"]
    rows = []
    for steps in (2, 4, 8):
        # the identity with TDHF, scheme against scheme: tdhf_pair has no norm balance, so neither has the CAS side here
        d = eng.propagate(st, _P(), tt, steps=steps, norm_balance=False)["dipole"]
        hh = tdhf_pair(sp, st.orbitals[0], _P(), tt, steps=steps)["dipole"]
        rows.append({"steps": steps, "cas_error": float(np.max(np.abs(d - ref))), "tdhf_error": float(np.max(np.abs(hh - ref))),
                     "cas_minus_tdhf": float(np.max(np.abs(d - hh)))})
    out["one_orbital_is_tdhf"] = {"rows": rows, "dipole_max": float(np.max(np.abs(ref))), "hf_energy": float(st.info["energy"]),
                                  "hf_reference": float(he.total_energy)}
    # the ladder (r_max 40, partial waves up to 3)
    at = hartree_fock("He", r_max=40.0)
    L3 = 3
    sp3 = PartialWaveSpace(at, L3)
    F = 0.005
    cis3 = TDCIS(at, [(1, 0)], l_max=L3, coupling="full", parity=-1)
    ladder = []
    for ms in [(0,), (0, 0), (0, 0, 0, 1, -1), (0, 0, 0, 0, 0, 1, -1, 1, -1), (0, 0, 0, 0, 0, 1, -1, 1, -1, 0, 1, -1, 2, -2)]:
        e = TDCASSCF(sp3, ms)
        s0 = e.ground_state(tol=1e-13, res_tol=1e-9)
        sF = e.ground_state(guess=s0.orbitals, F=F, tol=1e-13, res_tol=1e-9)
        ladder.append({"orbitals": len(ms), "m": list(ms), "energy": float(s0.info["energy"]),
                       "alpha_energy": float(-2 * (sF.info["energy"] - s0.info["energy"]) / F ** 2),
                       "alpha_dipole": float(-e.dipole(sF.orbitals, sF.C) / F)})
    out["ladder"] = {"rows": ladder, "tdcis_alpha": float(np.real(cis3.polarizability([0.0]))[0]), "exact_energy": float(HELIUM_EXACT),
                     "exact_alpha": 1.383192174455, "field": F, "r_max": 40.0, "l_max": L3}     # nonrelativistic, infinite nuclear mass (Lach, Jeziorski and Szalewicz 2004)
    return _clean(out)


def part_molecular_channels() -> dict:
    """C16, the library's side: the single-centre channels of an atom against TDCIS (an identity), and the single-centre
    Hartree-Fock of N2 (cc-pVTZ frozen 1s core from PySCF, valence on the single-centre grid) against PySCF at two
    partial-wave cutoffs: the convergence that the comparison with tRecX's haCC (cluster) has to beat."""
    from ultrafastq.manybody import TDCIS, hartree_fock
    from ultrafastq.manybody.molecular_channels import (
        MolecularChannels,
        SingleCentreBasis,
        SingleCentreHF,
        axial_nuclear_multipoles,
        linear_molecule,
        molecular_grid,
        pyscf_setup,
        space_without_nucleus,
    )
    out: dict = {}
    he = hartree_fock("He", r_max=20.0)
    L = 2
    B = SingleCentreBasis(space_without_nucleus(he.grid, L), [0], full_radial=True)
    hf = SingleCentreHF(B, [(0.0, 2.0)], {0: 1}).scf(tol=1e-12, comm_tol=1e-10)
    mc = MolecularChannels(hf, [(0, 0)], e_cut=3.0)
    cis = TDCIS(he, [(1, 0)], l_max=L, e_cut=3.0)
    w = [0.0, 0.3, 0.6]
    a_mc, a_cis = np.real(mc.polarizability(w)), np.real(cis.polarizability(w))
    out["helium_identity"] = {"energy_vs_hf": float(hf.energy - he.total_energy), "eps_vs_hf": float(hf.eps[0][0] - he.energies[(1, 0)]),
                              "polarizability_max_dev": float(np.max(np.abs(a_mc - a_cis))), "omega": w, "alpha": a_cis.tolist()}
    R = 2.0744
    md = linear_molecule([("N", -R / 2), ("N", R / 2)], basis="cc-pvtz")
    rows = []
    for Lm, ecut in ((8, 60.0), (12, 100.0)):
        t0 = time.time()
        grid = molecular_grid(md["nuclei"], 25.0)
        sp = space_without_nucleus(grid, Lm)
        V = axial_nuclear_multipoles(sp.r, md["nuclei"], 0)[0] / np.sqrt(4 * np.pi)
        Bm = SingleCentreBasis(sp, [0, 1], v0=V, e_cut=ecut)
        setup = pyscf_setup(md, Bm, n_core=2, L_core=4 * Lm)
        h = SingleCentreHF(Bm, md["nuclei"], setup["occupation"], core=setup["core"])
        h.scf(guess=setup["guess"], tol=1e-9, comm_tol=1e-6, max_iter=60)
        rows.append({"l_max": Lm, "e_cut": ecut, "energy": float(h.energy), "pyscf_energy": float(md["energy"]),
                     "difference": float(h.energy - md["energy"]), "core_projection_norms": [float(x) for x in h.core_projection_norms],
                     "eps_sigma": [float(x) for x in h.eps[0][:3]], "eps_pi": [float(x) for x in h.eps[1][:1]],
                     "seconds": round(time.time() - t0, 1)})
    out["n2"] = {"rows": rows, "pyscf_mo_energy": [float(x) for x in md["mo_energy"]], "bond": R, "basis": "cc-pvtz"}
    return _clean(out)


def part_nuclear_motion() -> dict:
    """The nuclear-motion layer on the SiH4 target: TDA excited states of neutral SiH4 (aug-cc-pVDZ, 24 states) along the totally
    symmetric stretch, their harmonic surfaces, and the decoherence and revival of the coherence of the lowest bright
    state with each other state in the one-mode model, against the published beat, decoherence and revival."""
    from pyscf import gto

    from ultrafastq.manybody.nuclear_motion import (
        AMU_ME,
        AU_FS,
        HarmonicSurfaces,
        decoherence_times,
        harmonic_surfaces_from_scan,
        pyscf_mode_scan,
    )
    r0 = 1.4798 / 0.529177210903
    mH = 1.00782503 * AMU_ME
    dirs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3.0)

    def build(q):
        delta = q / (2 * np.sqrt(mH))
        return gto.M(atom=[("Si", (0, 0, 0))] + [("H", tuple((r0 + delta) * d)) for d in dirs], basis="aug-cc-pvdz", unit="Bohr", verbose=0)
    Q = np.array([-14.0, -7.0, 0.0, 7.0, 14.0])
    sc = pyscf_mode_scan(build, Q, nstates=24)
    E = np.column_stack([sc["E0"]] + [sc["E0"] + sc["excitation"][:, j] for j in range(sc["excitation"].shape[1])])
    fit = harmonic_surfaces_from_scan(Q, E)
    ev = 27.211386245988
    w0 = float(fit["omega0"])
    t = np.linspace(0.0, 80.0 / AU_FS, 4001)
    pairs = []
    for j in range(2, E.shape[1]):
        if abs(fit["vertical"][j] - fit["vertical"][1]) * ev < 1e-6:            # the same (T2) manifold: no beat
            continue
        surf = HarmonicSurfaces(np.array([fit["vertical"][1], fit["vertical"][j]]), np.array([w0]),
                                np.array([[fit["omega"][1]], [fit["omega"][j]]]),
                                np.array([[fit["displacement"][1]], [fit["displacement"][j]]]))
        D = surf.overlap(0, 1, t)                                     # with the electronic phase
        d = decoherence_times(t * AU_FS, D)
        pairs.append({"state": j, "gap_ev": float((fit["vertical"][j] - fit["vertical"][1]) * ev), "beat_fs": d["beat_period"],
                      "decoherence_fs": d["decoherence"], "revival_fs": d["revival"], "revival_height": d["revival_height"],
                      "min_overlap": float(np.min(np.abs(D)))})
    return _clean({"excitation_ev_at_0": (sc["excitation"][2] * ev).tolist(), "character_at_0": sc["character"][2],
                   "omega_cm": (fit["omega"] / 4.556335e-6).tolist(), "displacement": fit["displacement"].tolist(),
                   "stretch_period_fs": float(2 * math.pi / w0 * AU_FS), "pairs": pairs,
                   "published": {"beat_fs": [1.31, 1.39], "decoherence_fs_max": 15.0, "revival_fs": [40.0, 55.0]}})


def part_tddft_adapters() -> dict:
    """C17, the library's side: the Octopus and SALMON readers on files in their formats (round trips and the kicked
    damped oscillator's cross-section against its closed form), and the runners' inputs for the cell's cases (neon and
    argon, a kick and the library's pulse)."""
    import tempfile

    from ultrafastq.benchmarks.independent import runners
    from ultrafastq.benchmarks.independent.tddft_outputs import format_checks
    out = {"format_checks": format_checks(), "inputs": {}}
    with tempfile.TemporaryDirectory(prefix="uq_c17_inputs_") as tmp:
        for el in ("Ne", "Ar"):
            for kind in ("kick", "pulse"):
                case = runners.TDDFTCase(el, kind=kind, E0=0.0534 if kind == "pulse" else 0.0, n_cycles=4.0, label=f"{el}_{kind}")
                for code in ("octopus", "salmon"):
                    meta = runners.prepare(case, code, Path(tmp) / f"{el}_{kind}_{code}")
                    out["inputs"][f"{el}_{kind}_{code}"] = {"stages": [s["stage"] for s in meta["stages"]], "output": meta["output"]}
    return _clean(out)


ND_C = 137.035999084


def _nd_case(l_max, terms, *, E0, omega, cycles, bounds, r_abs, width, dt, ppc, post=0.0, c=ND_C, share_every=None):
    from ultrafastq.tdse3d.nondipole3d import NondipoleAtom
    from ultrafastq.tdse3d.polarized import PolarizedPulse
    at = NondipoleAtom(l_max=l_max, m_max=1, c=c, bounds=bounds, r_abs=r_abs, width=width)
    at.terms = terms
    t0 = time.time()
    r = at.run(PolarizedPulse(E0, omega, cycles), dt=dt, pts_per_cycle=ppc, post_time=post, share_every=share_every)
    return at, r, time.time() - t0


_ND_SERIES_KEYS = ("t", "share", "share_ion_only", "share_direct", "P_atom", "P_free", "yield", "norm", "momentum_defect")


def _nd_share_row(at, r, L, sec) -> dict:
    s = at.photon_momentum_share(r)
    keep = ("share", "share_extrapolated", "share_tail_coefficient", "share_ion_only", "share_direct", "momentum_defect", "yield",
            "excitation_energy", "P_atom", "P_free")
    return {"l_max": L, **{k: float(s[k]) for k in keep if k in s}, "W": float(r["W"]), "P_ion": float(r["P_ion"]),
            "P_e": float(r["P_e"]), "norm": float(r["norm"][-1]),
            "series": [{k: float(v) for k, v in x.items() if k in _ND_SERIES_KEYS} for x in s.get("share_series", [])],
            "seconds": round(sec, 1)}


def part_nondipole_3d_box() -> dict:
    """The photon-momentum share of the 800-nm runs of ``nondipole_3d`` on a box of 600 a.u. that keeps the
    photoelectrons for 150 a.u. after the pulse: the share from the atom's momentum against the photoelectrons' own (c
    <p_x>_free - <H_0>_free)/(Y I_p), and the momentum balance <p_x>_free + P_atom = W/c, at l_max 30 and 40 (the
    partial waves' truncation of the quadrupole term is the balance's defect; about 45 minutes)."""
    E0, w0, nc, post = 0.05338, 0.057, 4.0, 150.0
    rows = []
    for L in (30, 40):
        at, r, sec = _nd_case(L, ("magnetic", "quadrupole"), E0=E0, omega=w0, cycles=nc, bounds=np.arange(0, 600.0 + 1e-9, 2.0),
                              r_abs=570.0, width=30.0, dt=0.05, ppc=100, post=post, share_every=25.0)
        rows.append(_nd_share_row(at, r, L, sec))
    return _clean({"rows": rows, "E0": E0, "omega": w0, "n_cycles": nc, "post_time": post, "Ip": 0.5, "box": 600.0,
                   "bound_set": "every negative-energy state of the box (l <= l_max, |m| <= 1)"})


def part_nondipole_3d() -> dict:
    """Cell nondipole-3d-longitudinal: the photon-momentum identity P_e + P_ion = W/c of the 3D TDSE with the
    first-order nondipole terms (hydrogen, 400 nm, 0.05 a.u., two cycles: each term's half and both, against the
    partial waves), the 1/c^2 law of the m = +-1 populations, and the photoelectron's share of I_p/c beyond its kinetic
    share (hydrogen at 800 nm and 1e14 W/cm^2, four cycles, the Coulomb force followed 300 a.u. after the pulse, r(t)
    every 25 a.u. from the atom's momentum P_ion + <p_x>_bound and extrapolated in 1/t) against the nondipole SFA of the
    same pulse on refined momentum grids."""
    from ultrafastq.strong_field.nondipole import sfa_photon_momentum_share
    out: dict = {"identity": [], "c": ND_C}
    small = dict(E0=0.05, omega=0.114, cycles=2.0, bounds=np.arange(0, 60.0 + 1e-9, 2.0), r_abs=50.0, width=10.0, dt=0.1, ppc=40)
    for L in (6, 10, 14, 20):
        for terms in (("magnetic",), ("quadrupole",), ("magnetic", "quadrupole")):
            if L > 6 and terms == ("magnetic",):
                continue
            _, r, sec = _nd_case(L, terms, **small)
            half = 0.5 if len(terms) == 1 else 1.0
            out["identity"].append({"l_max": L, "terms": list(terms), "ratio": float((r["P_e"] + r["P_ion"]) / (half * r["W"] / ND_C)),
                                    "W": float(r["W"]), "W_energy": float(r["W_energy"]), "norm": float(r["norm"][-1]),
                                    "seconds": round(sec, 1)})
    _, r1, _ = _nd_case(6, ("magnetic", "quadrupole"), **small)
    _, r2, _ = _nd_case(6, ("magnetic", "quadrupole"), c=2 * ND_C, **small)
    out["one_over_c2"] = float(r1["pop_m"][-1][[0, 2]].sum() / r2["pop_m"][-1][[0, 2]].sum())
    E0, w0, nc, post = 0.05338, 0.057, 4.0, 300.0
    share = []
    for L in (40, 60):
        at, r, sec = _nd_case(L, ("magnetic", "quadrupole"), E0=E0, omega=w0, cycles=nc, bounds=np.arange(0, 220.0 + 1e-9, 2.0),
                              r_abs=170.0, width=50.0, dt=0.05, ppc=100, post=post, share_every=25.0)
        share.append(_nd_share_row(at, r, L, sec))
    out["share_3d"] = {"rows": share, "E0": E0, "omega": w0, "n_cycles": nc, "post_time": post, "Ip": 0.5, "box": 220.0,
                       "bound_set": "every negative-energy state of the box (l <= l_max, |m| <= 1)"}
    sfa = []
    for n in (41, 61, 81):
        t0 = time.time()
        sv = sfa_photon_momentum_share(E0, w0, nc, 0.5, n=n)
        sfa.append({"n": n, "share": float(sv["share"]), "pz": float(sv["pz"]), "energy": float(sv["energy"]), "seconds": round(time.time() - t0, 1)})
    out["share_sfa"] = sfa
    out["literature"] = {"chelkowski2014_mean": 0.3, "klaiber2013_peak_tunnelling": 1.0 / 3.0}
    return _clean(out)


def part_scts_qi() -> dict:
    """SCTS-QI of hydrogen (800 nm, 1e14 W/cm^2, two cycles) started from the 3D TDSE's surface record at
    R = 25 a.u. (length gauge, l_max 16), its incoherent and coherent energy spectra against the TDSE's tSURFF spectrum
    of the same run, and the flux bookkeeping (the starts' total against the outgoing flux through R)."""
    from ultrafastq.strong_field.orbits import Sin2Pulse
    from ultrafastq.strong_field.scts_qi import qi_energy_spectrum, scts_qi_ensemble
    from ultrafastq.tdse3d.pulses import LibraryPulse
    from ultrafastq.tdse3d.solver import TDSE3D
    from ultrafastq.tdse3d.tsurff import tsurff_spectrum
    E0, w, nc = 0.0534, 0.057, 2.0
    t0 = time.time()
    sol = TDSE3D(l_max=16, dr=0.1, r_abs=80.0, width=40.0, gauge="length")
    run = sol.run(LibraryPulse(E0, w, nc), dt=0.05, pts_per_cycle=200, surface=25.0, post_time=300.0)
    rec = run["surface_record"]
    t_tdse = time.time() - t0
    E = np.linspace(0.005, 0.6, 120)
    ts = tsurff_spectrum(rec, E)
    t0 = time.time()
    ens = scts_qi_ensemble(Sin2Pulse(E0, w, nc), rec, n_theta=32, time_stride=8, weight_cut=1e-8)
    t_qi = time.time() - t0
    edges = np.linspace(0.0, 0.6, 31)
    sp = qi_energy_spectrum(ens, edges)
    ref = np.interp(sp["E"], E, ts["dPdE"])
    band = (sp["E"] > 0.02) & (sp["E"] < 0.5)
    return _clean({"tsurff_yield": float(ts["yield"]), "outgoing_flux": float(ens["outgoing_flux"]), "kept_flux": float(ens["kept_flux"]),
                   "unbound": float(sp["unbound_weight"]), "bound": float(sp["bound_weight"]), "orbits": int(ens["p"].shape[0]),
                   "E": sp["E"].tolist(), "incoherent": sp["incoherent"].tolist(), "coherent": sp["coherent"].tolist(), "tsurff": ref.tolist(),
                   "log10_rms_incoherent": float(np.sqrt(np.mean(np.log10(sp["incoherent"][band] / ref[band]) ** 2))),
                   "log10_rms_coherent": float(np.sqrt(np.mean(np.log10(np.maximum(sp["coherent"][band], 1e-30) / ref[band]) ** 2))),
                   "norm_end": float(run["norm"][-1]), "seconds_tdse": round(t_tdse, 1), "seconds_orbits": round(t_qi, 1)})


def part_xuv_tdcis_sbe() -> dict:
    """The smaller methods: the Henke index (f1 from f2 by Kramers-Kronig; the XUV term of argon's phase matching), the
    capillary modes (EH11's loss and group delay against Marcatili-Schmeltzer, the Gaussian coupling), TDCIS in the
    velocity gauge (the one-electron gauge invariance against the partial waves, the weak-pulse velocity response) and
    with irECS (hydrogen's cross-sections against Stobbe's, neon against the CAP, Lanczos against Arnoldi), the supercell
    SBE and its per-site jitter, the SBE's Hartree term, ADMM against NNLS and Tikhonov."""
    out: dict = {}
    # ---- Henke
    from ultrafastq.propagation import phasematching as pm
    from ultrafastq.propagation import xuv_optics as xo
    from ultrafastq.propagation.uppe import BORZSONYI_DENSITY
    kk = {}
    for el in ("He", "N", "Ne", "Ar", "Kr", "Xe"):
        energies = [60.0, 100.0, 200.0, 500.0, 1000.0]
        f1kk = xo.kramers_kronig_f1(el, energies)
        f1, _ = xo.scattering_factors(el, energies)
        kk[el] = float(np.max(np.abs(f1kk - f1)))
    d21 = xo.neutral_index_difference(21, "Ar", BORZSONYI_DENSITY, 800e-9)
    out["henke"] = {"kramers_kronig_max_abs_f1": kk, "ar_h21_xuv_over_ir": float(d21["xuv"] / d21["infrared"]),
                    "critical_ionization_ar_h21": float(pm.critical_ionization("Ar", q=21, xuv_index="henke")),
                    "critical_ionization_ar": float(pm.critical_ionization("Ar")),
                    "sigma_ar_50ev_mb": float(xo.henke_cross_section("Ar", 50.0) / 1e-22)}
    # ---- capillary
    w0 = 2 * np.pi * 2.99792458e8 / 800e-9
    cap = xo.Capillary(125e-6)
    out["capillary"] = {"alpha11_125um_800nm": float(cap.attenuation(w0)), "coupling_0p6435a": float(cap.coupling(0.6435 * 125e-6))}
    # ---- TDCIS in the velocity gauge and with irECS
    from ultrafastq.manybody.hartree_fock import CentralPotentialReference, atomic_grid, hartree_fock
    from ultrafastq.manybody.tdcis import TDCIS
    from ultrafastq.tdse3d.continuum import photoionization_cross_section
    from ultrafastq.tdse3d.fedvr import FEDVRGrid
    from ultrafastq.tdse3d.potentials import Coulomb
    from ultrafastq.tdse3d.pulses import LibraryPulse
    Hc = Coulomb(1.0)
    g = FEDVRGrid(np.arange(0, 30.0 + 1e-9, 2.0), 10)
    p = LibraryPulse(0.05, 0.5, 2.0)
    ts = np.linspace(0, p.tau, 251)
    gauge = []
    for L in (3, 5, 8):
        d = {}
        for gg in ("length", "velocity"):
            e = TDCIS(CentralPotentialReference(Hc, g), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=L,
                      e_cut=None, gauge=gg)
            d[gg] = e.run(p, ts, observe_every=10)["dipole"]
        gauge.append({"l_max": L, "max_abs_dipole_difference": float(np.max(np.abs(d["length"] - d["velocity"]))),
                      "dipole_max": float(np.max(np.abs(d["length"])))})
    out["velocity_gauge_one_electron"] = gauge
    w = np.array([0.55, 0.6, 0.8, 1.0, 1.5, 2.0])
    k6 = photoionization_cross_section(Hc, 1, 0, w)["sigma"]
    ecs_rows = []
    for R0, rmax in ((20.0, 30.0), (30.0, 40.0)):
        gg = FEDVRGrid(np.arange(0, rmax + 1e-9, 2.0), 10)
        e = TDCIS(CentralPotentialReference(Hc, gg), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=1,
                  parity=-1, gauge="velocity", ecs={"R0": R0, "theta": 0.4, "n_inf": 30, "alpha": 0.5})
        Hm = e.hamiltonian_matrix()
        ecs_rows.append({"R0": R0, "length": float(np.max(np.abs(e.cross_section(w, form="length", H=Hm)["sigma"] / k6 - 1))),
                         "velocity": float(np.max(np.abs(e.cross_section(w, form="velocity", H=Hm)["sigma"] / k6 - 1)))})
    out["irecs_hydrogen_cross_section"] = {"rows": ecs_rows, "omega": w.tolist(), "k": np.sqrt(2 * (w - 0.5)).tolist()}
    gn = atomic_grid(10, 150.0, order=8, growth=1.5, h_max=2.0)
    ne = hartree_fock("Ne", grid=gn)
    wn = np.array([1.5, 2.0, 2.5, 3.0, 4.0])
    kw = dict(l_max=2, coupling="full", e_cut=10.0, parity=-1)
    capn = TDCIS(ne, [(2, 0), (2, 1)], cap=(80.0, 3e-4, 2), **kw)
    R0n = float(gn.bounds[np.argmin(np.abs(gn.bounds - 40.0))])
    ecsn = TDCIS(ne, [(2, 0), (2, 1)], gauge="velocity", ecs={"R0": R0n, "theta": 0.4, "n_inf": 30, "alpha": 0.5}, **kw)
    sig = {(n_, f): eng.cross_section(wn, form=f)["sigma_mb"] for n_, eng in (("cap", capn), ("ecs", ecsn)) for f in ("length", "velocity")}
    out["irecs_neon"] = {"omega": wn.tolist(), **{f"{a}_{b}": v.tolist() for (a, b), v in sig.items()},
                         "ecs_vs_cap_length": float(np.max(np.abs(sig[("ecs", "length")] / sig[("cap", "length")] - 1))),
                         "ecs_vs_cap_velocity": float(np.max(np.abs(sig[("ecs", "velocity")] / sig[("cap", "velocity")] - 1))),
                         "velocity_over_length_minus_1": (sig[("ecs", "velocity")] / sig[("ecs", "length")] - 1).tolist()}
    # Lanczos against Arnoldi on hydrogen's irECS run (the inner norm's overshoot)
    gh = FEDVRGrid(np.arange(0, 40.0 + 1e-9, 2.0), 10)
    eh = TDCIS(CentralPotentialReference(Hc, gh), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=1,
               e_cut=30.0, gauge="velocity", ecs={"R0": 30.0, "theta": 0.4, "n_inf": 30, "alpha": 0.5})
    T = p.tau + 30.0
    n_out = int(round(T / p.tau * 40))
    tt = np.arange(n_out * 4 + 1) * (T / n_out / 4)
    arn = eh.run(p, tt, observe_every=4, tol=1e-12)
    eh.H.krylov = "lanczos"
    lan = eh.run(p, tt, observe_every=4, tol=1e-12)
    eh.H.krylov = "arnoldi"
    out["irecs_krylov"] = {"arnoldi_max_norm_minus_1": float(arn["norm"].max() - 1), "lanczos_max_norm_minus_1": float(lan["norm"].max() - 1),
                           "norm_end_arnoldi": float(arn["norm"][-1]), "norm_end_lanczos": float(lan["norm"][-1])}
    # ---- the SBE items
    from ultrafastq.solids.dephasing import _onsite_shifted, sbe_velocity_gauge_dephasing
    from ultrafastq.solids.excitonic import LatticeKernel, sbe_excitonic, soft_coulomb_1d
    from ultrafastq.solids.supercell import Supercell, _correlated_normal, sbe_supercell, supercell_jitter_ensemble
    from ultrafastq.solids.tight_binding import rice_mele
    m = rice_mele(separation=2.0)
    w14 = 0.014
    t = np.arange(0, 2 * np.pi / w14 * 2, 0.5)

    def F(tt):
        return 0.003 * np.sin(np.pi * tt / t[-1]) ** 2 * np.cos(w14 * tt)
    ident = {}
    for N in (5, 6):
        a = sbe_velocity_gauge_dephasing(m, F, t, dephasing="subspace", T2=300.0, tolerance=1e-8, n_k=N)
        b = sbe_supercell(Supercell(m, N), F, t, T2=300.0, tolerance=1e-8)
        ident[str(N)] = _rel(b["current"], a["current"])
    cell = Supercell(m, 7)
    s = np.array([0.004, -0.004])
    u = _correlated_normal(cell, "global", np.random.default_rng(0))
    sc = sbe_supercell(Supercell(m, 7, onsite=np.tile(s, cell.N) * u), F, t, T2=300.0, tolerance=1e-8)
    kk_ = sbe_velocity_gauge_dephasing(_onsite_shifted(m, s * u[0]), F, t, dephasing="subspace", T2=300.0, tolerance=1e-8, n_k=7)
    site = supercell_jitter_ensemble(m, F, t, n_cells=15, shifts=s, correlation="site", n_shots=8, seed=2, omega=w14, T2=300.0, tolerance=1e-8)
    glob = supercell_jitter_ensemble(m, F, t, n_cells=15, shifts=s, correlation="global", n_shots=8, seed=2, omega=w14, T2=300.0, tolerance=1e-8)
    q = np.asarray(site["orders"])

    def pick(d, o):
        return float(np.interp(o, q, d))
    out["supercell"] = {"identity": ident, "global_jitter_identity": _rel(sc["current"], kk_["current"]),
                        "coherent_over_incoherent_h3": {"site": pick(site["spectrum_coherent"], 3) / pick(site["spectrum_incoherent"], 3),
                                                        "global": pick(glob["spectrum_coherent"], 3) / pick(glob["spectrum_incoherent"], 3)}}
    inter = soft_coulomb_1d(strength=0.2, softening=2.0, screening_length=16.0)
    hart = {}
    for sep in (0.0, 2.0):
        mm = rice_mele(separation=sep)
        kern = LatticeKernel(mm, inter, 24)
        a = sbe_excitonic(mm, F, t, kernel=kern, T2=300.0, exchange=False)
        b = sbe_excitonic(mm, F, t, kernel=kern, T2=300.0, exchange=False, hartree=True)
        hart[str(sep)] = _rel(b["current"], a["current"])
    out["sbe_hartree"] = {"current_change": hart}
    # ---- ADMM
    from scipy.optimize import nnls

    from ultrafastq.expdata.stochastic_spectroscopy import admm_nonnegative, discrepancy_lambda, tikhonov
    rng = np.random.default_rng(4)
    A = np.abs(rng.standard_normal((300, 120)))
    x = np.zeros(120)
    x[[20, 21, 60, 95]] = [1.0, 0.5, 0.8, 0.3]
    b = A @ x
    s1 = admm_nonnegative(A, b)
    sig_ = 0.02 * float(np.max(b))
    bn = b + sig_ * rng.standard_normal(b.size)
    dl = discrepancy_lambda(A, bn, sig_)
    xs = dl["solution"]["x"]
    out["admm"] = {"nnls_identity": float(np.max(np.abs(s1["x"] - nnls(A, b)[0]))), "iterations": int(s1["iterations"]),
                   "support": sorted(int(i) for i in np.nonzero(xs > 0.05)[0]), "true_support": [20, 21, 60, 95],
                   "error_admm": float(np.linalg.norm(xs - x)), "error_tikhonov": float(np.linalg.norm(tikhonov(A, bn, 1.0) - x)),
                   "mu": float(dl["mu"])}
    return _clean(out)


def part_kraken_argon() -> dict:
    """The argon KRAKEN record: the spin-orbit-split TDCIS of argon's 3p holes (j = 3/2, 1/2, Delta = 0.1775 eV; the
    CAP's flux by hole) at the photon energy of the measurement (30 eV), the branching ratio of the two ionic states, and
    the photoelectron's purity in the two-channel model p_3/2^2 + p_1/2^2 + 2 p_3/2 p_1/2 O^2, O = exp(-Delta^2/(8 s^2)),
    for XUV spectral amplitudes of rms width s: the incoherent floor and the widths that give the measured and the
    published RRPAE purities."""
    from ultrafastq.manybody import TDCIS, atomic_grid, hartree_fock
    ev = 27.211386245988
    D = 0.1775 / ev
    t0 = time.time()
    ar = hartree_fock("Ar", grid=atomic_grid(18, 100.0, order=8, growth=1.4, h_max=2.0))
    e = TDCIS(ar, [(3, 1)], spin="spin_orbital", splitting={(3, 1): D}, l_max=2, coupling="full", e_cut=4.0, parity=-1,
              cap=(60.0, 5e-4, 2))
    w = np.array([28.0, 30.0, 32.0]) / ev
    ps = e.partial_cross_sections(w, method="eig")
    per = {k: np.asarray(v, float) for k, v in ps["sigma_mb"].items()}
    j32, j12 = per["3p3/2"], per["3p1/2"]
    out = {"omega_ev": (w * ev).tolist(), "sigma_mb": {k: v.tolist() for k, v in per.items()}, "dim": int(e.dim),
           "seconds": round(time.time() - t0, 1), "holes": [h.label for h in e.holes],
           "branching_32_over_12": (j32 / j12).tolist(), "total_mb": np.asarray(ps["sigma_total_mb"], float).tolist()}
    p32 = float(j32[1] / (j32[1] + j12[1]))
    p12 = 1.0 - p32
    floor = p32**2 + p12**2

    def purity(s_ev):
        O = math.exp(-(0.1775 ** 2) / (8 * s_ev ** 2))
        return floor + 2 * p32 * p12 * O * O

    def width_for(g):
        from scipy.optimize import brentq
        return brentq(lambda s: purity(s) - g, 0.01, 1.0)
    s_meas, s_rrpae = width_for(0.65), width_for(0.61)
    out["model"] = {"p32": p32, "incoherent_floor": floor, "width_rms_ev_for_measured": s_meas, "width_rms_ev_for_rrpae": s_rrpae,
                    "fwhm_intensity_ev_for_measured": 2 * math.sqrt(2 * math.log(2)) * s_meas,
                    "fwhm_intensity_ev_for_rrpae": 2 * math.sqrt(2 * math.log(2)) * s_rrpae}
    out["published"] = {"purity_measured": 0.65, "purity_measured_ci95": 0.02, "purity_rrpae": 0.61, "purity_helium": 0.94,
                        "purity_helium_ci95": 0.06, "concurrence_measured": 0.84, "concurrence_rrpae": 0.88, "fidelity": 0.98,
                        "photon_ev": 30.0, "spin_orbit_mev": 177.0, "doi": "10.1038/s41566-024-01607-8"}
    return _clean(out)


PARTS = {"full_tail_tdse": part_full_tail_tdse, "caustics": part_caustics, "expansion_routes": part_expansion_routes,
         "expansion_exact_partners": part_expansion_exact_partners, "rzt_table": part_rzt_table, "rzt_exact_reading": part_rzt_exact_reading,
         # the molecular and uncertainty engines
         "nondipole_3d_box": part_nondipole_3d_box, "field_object": part_field_object, "emulators": part_emulators, "retrieval": part_retrieval,
         "supermodes": part_supermodes, "maxwell_bloch": part_maxwell_bloch, "tdcasscf": part_tdcasscf,
         "molecular_channels": part_molecular_channels, "nuclear_motion": part_nuclear_motion,
         "tddft_adapters": part_tddft_adapters, "nondipole_3d": part_nondipole_3d, "scts_qi": part_scts_qi,
         "xuv_tdcis_sbe": part_xuv_tdcis_sbe, "kraken_argon": part_kraken_argon}


def main(argv):
    names = [a for a in argv if not a.startswith("--")]
    ingest = argv[argv.index("--ingest") + 1] if "--ingest" in argv else None
    if ingest:
        names = [n for n in names if n != ingest]
    names = list(PARTS) if not names or names == ["all"] else names
    unknown = [n for n in names if n not in PARTS]
    if unknown:
        raise SystemExit(f"unknown parts {unknown}; the parts are {list(PARTS)}")
    PKG.mkdir(parents=True, exist_ok=True)
    for name in names:
        t0 = time.time()
        d = PARTS[name](ingest) if name in ("full_tail_tdse", "expansion_exact_partners") else PARTS[name]()
        txt = json.dumps(_clean(d), indent=1, sort_keys=True, allow_nan=False) + "\n"
        (PKG / f"{name}.json").write_text(txt, encoding="utf-8")
        print(f"{name}: {time.time() - t0:.0f} s, {len(txt) / 1024:.0f} KiB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
