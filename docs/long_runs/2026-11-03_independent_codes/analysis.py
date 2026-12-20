"""The independent-code runs, re-analysed: docs/long_runs/2026-11-03_independent_codes/data/derived.json and its
packaged copy src/ultrafastq/benchmarks/data/long_runs/2026-11-03_independent_codes.json, read by the checks
of these runs (``benchmarks.long_runs.independent_codes``) and the cells they re-score.

The extracts (docs/long_runs/2026-11-03_independent_codes/extract.py) are re-analysed with the measures of the bundle's merge (``merge_phase_c.py`` of
``cluster_bundle_phase_c``, the checks of ``docs/long_runs/2026-11-03_independent_codes/specification.md`` stated before the runs), and the merge's values
are reproduced where it scored; the re-analysis adds:

* PC-1: tRecX's field read back from its ``Laser`` file (``external_outputs.trecx_laser_field``) on the
  operator's pulse check, against the library's pulse;
* PC-2: the library's two cross-sections against each other (TDCIS, length and velocity; the 3D SAE) at 27-82 eV, and
  the three settings the codes rejected, with the runner's corrected inputs of the same cases;
* PC-4: the CAS energies against helium's exact energy, and the yield the norm's overshoot hides;
* PC-7: the spectral widths of the pumped regime by the interpolated half maximum above the noise floor (the merge
  counted the grid points above half the maximum, on a grid of 0.63 core-hole widths), the predictions under both
  measures, and the time-bandwidth products;
* PC-9: the normal modes by symmetry (``nuclear_motion.xy4_modes``), and the bracket of the measured beat between the
  two bases.

Usage: ``python docs/long_runs/2026-11-03_independent_codes/analysis.py`` (minutes: the emulators of PC-5 and the overlaps of PC-9).
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(HERE, "data")
RAW = os.path.join(DATA, "raw")
OUT = os.path.join(DATA, "derived.json")
PACKAGED = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "long_runs/2026-11-03_independent_codes.json")
EV = 27.211386245988
HFS = 4.135667696                       # h in eV fs
AU_I = 3.50944758e16
W400 = 45.5633525 / 400.0
HE_EXACT = -2.903724377034              # helium's nonrelativistic ground-state energy (hartree; Pekeris, Drake)


def _json(name):
    with open(os.path.join(RAW, name)) as f:
        return json.load(f)


def _npz(name):
    z = np.load(os.path.join(RAW, name), allow_pickle=False)
    return {k: z[k] for k in z.files}


def _db_rms(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = (a > 0) & (b > 0)
    return float(np.sqrt(np.mean((10 * np.log10(a[ok] / b[ok])) ** 2))) if ok.any() else float("nan")


def _orders_spectrum(t, d, omega0, orders):
    """|A(q w0)|^2 at the odd orders (the merge's measure: the library's harmonic amplitude, Hann window)."""
    from ultrafastq.benchmarks.independent.external_outputs import harmonic_amplitude
    t, d = np.asarray(t, float), np.asarray(d, float)
    dt = float(np.median(np.diff(t)))
    tu = np.arange(t[0], t[-1] + 0.5 * dt, dt)
    du = np.interp(tu, t, d)
    sp = harmonic_amplitude(tu, du, omega0, form="length", dt=dt)
    w, s = np.asarray(sp["omega"]), np.asarray(sp["spectrum"])
    return np.array([float(np.interp(q * omega0, w, s)) for q in orders])


# ------------------------------------------------------------------------------------------------------------
def pc1():
    from ultrafastq.benchmarks.independent.external_outputs import trecx_laser_field
    z = _npz("pc1.npz")
    meta = json.loads(str(z["meta"]))
    orders = {"He": list(range(3, 15, 2)), "N2": list(range(3, 11, 2)), "CO": list(range(3, 11, 2))}
    out = {"systems": {}}
    for system in ("He", "N2", "CO"):
        t0, dt, n = z[f"t_axis/{system}"]
        t = t0 + dt * np.arange(int(n))
        runs = {}
        for key in sorted((k for k in meta if k.startswith(f"library_{system}_l")), key=lambda k: int(k.split("_l")[1])):
            L = int(key.split("_l")[1])
            m = meta[key]
            S = _orders_spectrum(t, z[f"{key}/dipole"], W400, orders[system])
            runs[L] = {"yield": 1.0 - m["norm_last"], "norm_max": m["norm_max"], "hf_energy": m["hf_energy"],
                       "reference_energy": m["reference_energy"], "hf_minus_reference": m["hf_energy"] - m["reference_energy"],
                       "dim": m["dim"], "koopmans_ev": (np.asarray(z[f"{key}/koopmans"]) * EV).tolist(), "hhg": S.tolist(),
                       "hole_populations_end": m["hole_populations_last"], "hours": m["seconds"] / 3600.0}
        Ls = sorted(runs)
        a, b = runs[Ls[-2]], runs[Ls[-1]]
        conv = {"l_max": [Ls[-2], Ls[-1]], "yield_rel": abs(a["yield"] / b["yield"] - 1), "hhg_rms_db": _db_rms(a["hhg"], b["hhg"])}
        out["systems"][system] = {"runs": {str(k): v for k, v in runs.items()}, "convergence": conv,
                                  "orders": orders[system], "field_peak": float(np.max(np.abs(z[f"field/{system}"])))}
    he = out["systems"]["He"]["convergence"]
    out["checks"] = {
        "library_norms_at_most_1": bool(all(r["norm_max"] <= 1 + 1e-12 for s in out["systems"].values() for r in s["runs"].values())),
        "n2_co_converged": bool(all(out["systems"][s]["convergence"]["yield_rel"] <= 0.02 and out["systems"][s]["convergence"]["hhg_rms_db"] <= 0.1
                                    for s in ("N2", "CO"))),
        "he_converged": bool(he["yield_rel"] <= 0.02 and he["hhg_rms_db"] <= 0.1),
        "trecx_ran": False}
    # tRecX's field, read back from the operator's pulse check (the library's haCC pulse on tRecX's 1D tutorial system)
    r = trecx_laser_field(os.path.join(RAW, "trecx_pulse_check_laser.txt"))
    w, E0 = W400, math.sqrt(2e14 / AU_I)
    T = 16.5 * 2 * math.pi / w
    s = r["t"] - T / 2
    inside = np.abs(s) <= T / 2
    env = np.cos(math.pi * s / T) ** 2
    A = -(E0 / w) * env * np.sin(w * s)
    E = (E0 / w) * (-(math.pi / T) * np.sin(2 * math.pi * s / T) * np.sin(w * s) + env * w * np.cos(w * s))
    out["trecx"] = {"ran": False, "commit": "fd6da402331a9fbe4e705c5c87068f2c987622d1 (github.com/tRecX-project/tRecX, 2025-06-30)",
                    "reason": "haCC's ionic and neutral states come from COLUMBUS data that are not public for these systems; the "
                              "developer host, where they are requested, is unreachable from the cluster (DATA_REQUEST.md)",
                    "laser_read_back": {"A_rel_max_dev": float(np.max(np.abs(r["A"][inside] - A[inside])) / np.max(np.abs(A))),
                                        "E_rel_max_dev": float(np.max(np.abs(r["E"][inside] - E[inside])) / np.max(np.abs(E))),
                                        "raw_field_column_rel_max_dev": float(np.max(np.abs(r["field_column"][inside] - E[inside])) / np.max(np.abs(E))),
                                        "rows": int(r["t"].size)}}
    out["cell"] = "pending"
    return out


# ------------------------------------------------------------------------------------------------------------
def pc2():
    from ultrafastq.benchmarks.independent import runners
    d = _json("pc2.json")
    out = {"atoms": {}}
    for atom in ("Ne", "Ar"):
        k = d["library"][f"{atom}_kick"]
        w = np.asarray(k["omega"], float)
        band = (w >= 1.0) & (w <= 3.0)
        sl, sv = np.asarray(k["sigma_mb"]["length"], float), np.asarray(k["sigma_mb"]["velocity"], float)
        ws, ss = np.asarray(k["sae"]["omega"], float), np.asarray(k["sae"]["sigma_mb"], float)
        sae_on = np.interp(w[band], ws, ss)
        p = d["library"][f"{atom}_pulse"]
        q = list(range(3, 22, 2))
        Sc = _orders_spectrum(p["t"], p["dipole"], 0.057, q)
        Ss = _orders_spectrum(p["sae"]["t"], p["sae"]["dipole"], 0.057, q)
        out["atoms"][atom] = {
            "tdcis_length_vs_velocity_rms_db": _db_rms(sl[band], sv[band]),
            "tdcis_vs_sae_rms_db": _db_rms(sl[band], sae_on),
            "tdcis_sigma_mb_at": {f"{e:g} eV": float(np.interp(e / EV, w, sl)) for e in (27.2, 40.0, 54.4, 81.6)},
            "sae_sigma_mb_at": {f"{e:g} eV": float(np.interp(e / EV, ws, ss)) for e in (27.2, 40.0, 54.4, 81.6)},
            "pulse_hhg_tdcis_vs_sae_rms_db": _db_rms(Sc, Ss), "pulse_ionization": {"tdcis": 1 - p["norm"], "sae": p["sae"]["ionization"]},
            "hf_energy": k["hf_energy"], "hours": (k["seconds"] + p["seconds"]) / 3600.0}
    lines = {name: v["status"] for name, v in d["tddft"]["lines"].items()}
    inputs = d["tddft"]["inputs"]
    old_oct, old_sal = inputs["Ne_kick_octopus/inp.gs"], inputs["Ne_kick_salmon/Ne_kick_dft.inp"]
    case = runners.TDDFTCase("Ne", kind="kick", kick=0.005, dt=0.025, t_end=1000.0, label="Ne_kick")
    new_oct = runners.octopus_inputs(case)["gs"]
    new_sal = runners.salmon_input(case, stage="dft", pseudo_file="./missing.psp8")
    n, al = runners.salmon_box(case)
    out["tddft"] = {"lines": lines, "ran": sum(v == "ran" for v in lines.values()),
                    "rejections": {"octopus": "the obsolete 'Units' variable (Octopus 14 and later work in atomic units only)",
                                   "salmon_box": "the box 2 x 20 bohr is not a whole number of 0.3-bohr steps",
                                   "salmon_nelec": "nelec = Z (Ne 10, Ar 18) for pseudopotentials of zion 8"},
                    "release_2_25_inputs": {"octopus_units": "Units = atomic" in old_oct, "salmon_nelec_10": "nelec = 10" in old_sal,
                                            "salmon_al_40": "al = 40.000000d0" in old_sal},
                    "release_2_27_inputs": {"octopus_units": "Units" in new_oct, "salmon_nelec": int(new_sal.split("nelec = ")[1].split()[0]),
                                            "salmon_n": n, "salmon_al": al},
                    "codes": {"octopus": "15.1", "salmon": "2.2.2", "libxc": "6.2.2",
                              "pseudopotentials": "PseudoDojo ONCVPSP-LDA-PDv0.4 Ne and Ar (zion 8)"}}
    out["checks"] = {"tddft_lines_ran": out["tddft"]["ran"] == len(lines),
                     "inputs_corrected": bool(not out["tddft"]["release_2_27_inputs"]["octopus_units"]
                                              and out["tddft"]["release_2_27_inputs"]["salmon_nelec"] == 8
                                              and abs(al / case.spacing - n) < 1e-9)}
    out["cell"] = "pending"
    return out


# ------------------------------------------------------------------------------------------------------------
def pc3():
    from ultrafastq.strong_field.nondipole import sfa_photon_momentum_share
    d = _json("pc3.json")
    keys = ("intensity", "wavelength", "cycles", "l_max", "m_max", "box", "post", "share", "share_extrapolated", "share_direct",
            "momentum_defect", "norm", "yield", "seconds")
    rows = sorted(({k: v.get(k) for k in keys} for v in d.values()), key=lambda r: (r["wavelength"], r["intensity"], r["l_max"], r["m_max"]))
    sfa = {}
    for I, lam in sorted({(r["intensity"], r["wavelength"]) for r in rows}):
        sfa[f"{lam:g}nm_{I:.2e}"] = float(sfa_photon_momentum_share(math.sqrt(I / AU_I), 45.5633525 / lam, 4.0, 0.5, n=81)["share"])

    def pick(I, lam, L, M=1):
        return next((r for r in rows if abs(r["intensity"] / I - 1) < 1e-6 and r["wavelength"] == lam and r["l_max"] == L and r["m_max"] == M), None)
    a = pick(1e14, 800, 80)
    checks = {"momentum_balance_1pct": bool(a["norm"] >= 0.999 and abs(a["momentum_defect"]) <= 0.01)}
    lmax = {}
    for I in (1e14, 2e14):
        r60, r80 = pick(I, 800, 60), pick(I, 800, 80)
        lmax[f"{I:.0e}"] = abs(r60["share_extrapolated"] - r80["share_extrapolated"])
        checks[f"l_max_converged_{I:.0e}"] = bool(lmax[f"{I:.0e}"] <= 0.02)
    m1, m2 = pick(1e14, 800, 60, 1), pick(1e14, 800, 60, 2)
    checks["m_max_converged"] = bool(abs(m1["share_extrapolated"] - m2["share_extrapolated"]) <= 0.01)
    s3 = a["share_extrapolated"]
    ss = sfa["800nm_1.00e+14"]
    by = [{"wavelength": r["wavelength"], "intensity": r["intensity"], "l_max": r["l_max"], "share_3d": r["share_extrapolated"],
           "share_sfa": sfa[f"{r['wavelength']:g}nm_{r['intensity']:.2e}"]} for r in rows if r["m_max"] == 1]
    return {"rows": rows, "sfa_share": sfa, "l_max_change": lmax, "m_max_change": abs(m1["share_extrapolated"] - m2["share_extrapolated"]),
            "checks": checks, "cell": {"share_3d": s3, "share_sfa": ss, "difference": s3 - ss, "by_case": by,
                                       "chelkowski2014": 0.3, "klaiber2013": 1.0 / 3.0}}


# ------------------------------------------------------------------------------------------------------------
def pc4():
    z = _npz("pc4.npz")
    meta = json.loads(str(z["meta"]))
    q = list(range(3, 15, 2))
    runs, spec = {}, {}
    for key in sorted(meta):
        spec[key] = _orders_spectrum(z[f"{key}/t"], z[f"{key}/dipole"], W400, q)
        norm = z[f"{key}/norm"]
        runs[key] = {"norm_max": float(np.max(norm)), "norm_end": float(norm[-1]), "yield_from_norm": float(1 - norm[-1]),
                     "energy": float(meta[key]["energy"]), "energy_minus_exact": float(meta[key]["energy"] - HE_EXACT),
                     "orbitals": int(meta[key]["orbitals"]), "hhg": spec[key].tolist(), "hours": meta[key]["seconds"] / 3600.0,
                     "defect_max": float(np.max(np.abs(z[f"{key}/defect"][1:] - 1.0))) if z[f"{key}/defect"].size > 1 else None}
    a, b = "casscf_n5_s10", "casscf_n5_s20"
    dt_dev = float(np.max(np.abs(z[f"{a}/dipole"] - z[f"{b}/dipole"])) / np.max(np.abs(z[f"{b}/dipole"])))
    checks = {"norm_at_most_1_plus_1e-5": bool(all(r["norm_max"] <= 1 + 1e-5 for r in runs.values())),
              "step_converged_1e-3": bool(dt_dev <= 1e-3), "ladder_converged_1db": None}
    return {"runs": runs, "dt_rel_dev": dt_dev, "hhg_rms_db_s10_vs_s20": _db_rms(spec[a], spec[b]),
            "hhg_rms_db_n2_vs_n5": _db_rms(spec["casscf_n2_s10"], spec[b]), "hhg_rms_db_n1_vs_n5": _db_rms(spec["casscf_n1_s10"], spec[b]),
            "ladder": "not evaluated: CAS(2,9) ran out of time twice (72 h, then Della's 6-day cap; no checkpoint in the worker)",
            "checks": checks, "exact_energy": HE_EXACT}


# ------------------------------------------------------------------------------------------------------------
def _adk_yield(lnI, cep):
    from ultrafastq.strong_field.ionization_rates import adk_rate
    w0, nc, Ip = 0.057, 2.0, 0.5
    tt = np.linspace(0.0, 2 * math.pi * nc / w0, 2001)
    E0 = math.sqrt(1e14 * math.exp(lnI) / AU_I)
    F = np.abs(E0 * np.sin(math.pi * tt / tt[-1]) ** 2 * np.cos(w0 * tt + cep))
    return 1 - math.exp(-float(np.trapezoid(adk_rate(np.maximum(F, 1e-6), Ip), tt)))


def pc5():
    from ultrafastq.uq.emulators import CoKriging, GaussianProcess, Input, PolynomialChaos, _tensor_quadrature
    d = _json("pc5.json")
    ins = [Input("normal", 0.0, 0.1, "ln I/I0"), Input("periodic", 0.0, 2 * math.pi, "cep")]
    xg, wg = np.polynomial.hermite_e.hermegauss(24)
    direct = {"ionization": 0.0, "h15_25": 0.0}
    for i in range(24):
        for j in range(16):
            r = d[f"direct_i{i}_j{j}"]
            for k in direct:
                direct[k] += wg[i] / math.sqrt(2 * math.pi) / 16 * r[k]
    nodes, weights = _tensor_quadrature(ins, [16, 24])
    out = {"direct": direct, "nodes": {"direct": 384}}
    for n in (16, 32, 64):
        X, Y = [], {"ionization": [], "h15_25": []}
        for kk in range(n):
            r = d[f"design{n}_k{kk}"]
            X.append([math.log(r["intensity"] / 1e14), r["cep"]])
            for k in Y:
                Y[k].append(r[k])
        X = np.asarray(X)
        row = {}
        for k in Y:
            y = np.asarray(Y[k])
            gp = GaussianProcess(ins, seed=0).fit(X, y)
            v, e = gp.integral(nodes, weights)
            deg = 6
            while deg > 1 and PolynomialChaos(ins, deg).alphas.shape[0] > n / 2:
                deg -= 1
            pc = PolynomialChaos(ins, deg).fit(X, y)
            row[k] = {"gp": [float(v), float(e)], "pce": [float(pc.mean), float(pc.mean_error)], "pce_degree": deg,
                      "gp_sigmas": float(abs(v - direct[k]) / e), "pce_sigmas": float(abs(pc.mean - direct[k]) / pc.mean_error),
                      "gp_rel": float(v / direct[k] - 1), "pce_rel": float(pc.mean / direct[k] - 1)}
            row[k]["gp_within_2sigma"] = row[k]["gp_sigmas"] <= 2.0
            row[k]["pce_within_2sigma"] = row[k]["pce_sigmas"] <= 2.0
            # the Gaussian process of the logarithm (positive yields), lognormal quadrature in closed form, and the
            # leave-one-out inflation of the linear one
            gl = GaussianProcess(ins, seed=0, transform="log").fit(X, y)
            vl, el = gl.integral(nodes, weights)
            vc, ec = gp.integral(nodes, weights, calibrated=True)
            row[k].update({"gp_log": [float(vl), float(el)], "gp_log_sigmas": float(abs(vl - direct[k]) / el),
                           "gp_log_rel": float(vl / direct[k] - 1), "gp_loo_scale": float(gp.loo_scale),
                           "gp_calibrated_sigmas": float(abs(vc - direct[k]) / ec)})
            row[k]["gp_log_within_2sigma"] = row[k]["gp_log_sigmas"] <= 2.0
        if n == 16:
            Xl = np.array([[0.1 * x, c] for x in np.linspace(-2.5, 2.5, 6) for c in np.linspace(0, 2 * math.pi, 4, endpoint=False)])
            yl = np.array([_adk_yield(a, c) for a, c in Xl])
            ck = CoKriging(ins).fit(Xl, yl, X, np.asarray(Y["ionization"]))
            v, e = ck.integral(nodes, weights)
            row["cokriging_ionization"] = {"value": [float(v), float(e)], "sigmas": float(abs(v - direct["ionization"]) / e)}
            row["cokriging_ionization"]["within_2sigma"] = row["cokriging_ionization"]["sigmas"] <= 2.0
        out[f"design{n}"] = row
    d64 = out["design64"]
    out["checks"] = {"emulated_within_2sigma_64": bool(all(d64[k]["gp_within_2sigma"] and d64[k]["pce_within_2sigma"] for k in ("ionization", "h15_25"))),
                     "pce_within_2sigma_64": bool(all(d64[k]["pce_within_2sigma"] for k in ("ionization", "h15_25"))),
                     "designs_16_32_within_2sigma": bool(all(out[f"design{n}"][k][f"{m}_within_2sigma"] for n in (16, 32)
                                                             for k in ("ionization", "h15_25") for m in ("gp", "pce"))),
                     "log_gp_within_2sigma_all": bool(all(out[f"design{n}"][k]["gp_log_within_2sigma"] for n in (16, 32, 64)
                                                          for k in ("ionization", "h15_25")))}
    return out


# ------------------------------------------------------------------------------------------------------------
def pc6():
    d = _json("pc6.json")
    rows = sorted(({"bins": v["bins"], "bond": v["bond"], "n_signal_total": float(sum(v["n_signal"])), "discarded": v["discarded"],
                    "max_bond": v["max_bond"], "hours": v["seconds"] / 3600.0} for v in d.values()), key=lambda r: (r["bins"], r["bond"]))
    tot = {(r["bins"], r["bond"]): r["n_signal_total"] for r in rows}
    dev = {nb: abs(tot[(nb, 32)] / tot[(nb, 64)] - 1) for nb in (16, 32, 64)}
    per_bin = {nb: tot[(nb, 64)] / nb for nb in (16, 32, 64)}
    return {"rows": rows, "bond_rel_dev": {str(k): v for k, v in dev.items()}, "photons_per_bin": {str(k): v for k, v in per_bin.items()},
            "checks": {"bond_converged_1e-3": bool(dev[64] <= 1e-3)}}


# ------------------------------------------------------------------------------------------------------------
def _fwhm_grid(x, y):
    y = np.asarray(y, float)
    idx = np.nonzero(y >= 0.5 * y.max())[0]
    return float(x[idx[-1]] - x[idx[0]])


def _fwhm_interp(x, y, floor=0.0):
    """The width at half the maximum above ``floor``, the crossings interpolated linearly between grid points."""
    x, y = np.asarray(x, float), np.asarray(y, float) - floor
    i = int(np.argmax(y))
    h = 0.5 * y[i]
    lo = i
    while lo > 0 and y[lo] > h:
        lo -= 1
    hi = i
    while hi < y.size - 1 and y[hi] > h:
        hi += 1
    xl = x[lo] + (h - y[lo]) * (x[lo + 1] - x[lo]) / (y[lo + 1] - y[lo])
    xr = x[hi - 1] + (h - y[hi - 1]) * (x[hi] - x[hi - 1]) / (y[hi] - y[hi - 1])
    return float(xr - xl)


def pc7():
    z = _npz("pc7.npz")
    meta = json.loads(str(z["meta"]))
    out = {"cascade": {}, "gain": {}, "linker": {}}
    for key in sorted(k for k in meta if k.startswith("cascade_")):
        f, fe, ex, tau = z[f"{key}/flux"], z[f"{key}/flux_err"], z[f"{key}/flux_exact"], z[f"{key}/tau"]
        zz = np.abs(f - ex) / np.maximum(fe, 1e-300)
        out["cascade"][key] = {"n": int(meta[key]["n"]), "z_max": float(np.max(zz[1:])),
                               "photons_ratio": float(np.trapezoid(f, tau) / np.trapezoid(ex, tau)), "trajectories": int(meta[key]["trajectories"]),
                               "flux_ratio_at_tau_0": float(f[0] / ex[0]), "flux_ratio_end": float(f[-1] / ex[-1])}
    for key in sorted(k for k in meta if k.startswith("gain_")):
        f, cl, pu, tau = z[f"{key}/flux"], z[f"{key}/closure"], z[f"{key}/pop_u_mean"], z[f"{key}/tau"]
        fin = bool(np.all(np.isfinite(f)))
        out["gain"][key] = {"coupling": float(meta[key]["coupling"]), "finite": fin,
                            "first_nan_tau": None if fin else float(tau[int(np.argmax(~np.isfinite(f)))]),
                            "flux_over_closure_end": float(f[-1] / cl[-1]) if fin and cl[-1] > 0 else None,
                            "depletion_end": float(1 - pu[-1] / math.exp(-float(tau[-1]))) if fin else None,
                            "g2_end": float(z[f"{key}/g2"][-1]) if fin else None, "closure_end": float(cl[-1])}
    for key in sorted(k for k in meta if k.startswith("linker_")):
        fr, sp, tau, fl = z[f"{key}/frequency"], z[f"{key}/spectrum"], z[f"{key}/tau"], z[f"{key}/flux"]
        floor = float(np.median(sp[np.abs(fr) > 50]))
        wi, ft = _fwhm_interp(fr, sp, floor), _fwhm_interp(tau, fl)
        out["linker"][key] = {"gain": float(meta[key]["gain"]), "spectrum_fwhm_grid": _fwhm_grid(fr, sp), "spectrum_fwhm": wi,
                              "spectrum_floor_over_peak": floor / float(np.max(sp)), "flux_fwhm_grid": _fwhm_grid(tau, fl), "flux_fwhm": ft,
                              "time_bandwidth": wi * ft, "photons_mean": meta[key]["photons"]["mean"],
                              "g2_peak": float(z[f"{key}/g2"][int(np.argmax(fl))]), "frequency_step": float(fr[1] - fr[0])}
    herm = [v for k, v in out["cascade"].items() if k.endswith("_hermitian")]
    pred = {}
    for v in ("hermitian", "phenomenological"):
        L = {g: out["linker"][f"linker_g{g}_{v}"] for g in (10, 20, 40)}
        for m, sfx in (("spectrum_fwhm", ""), ("spectrum_fwhm_grid", "_grid")):
            pred[f"gain_narrowing_{v}{sfx}"] = bool(L[10][m] < 1.0)
            pred[f"saturation_broadening_{v}{sfx}"] = bool(L[40][m] > L[20][m])
        pred[f"output_shorter_than_pump_{v}"] = bool(L[40]["flux_fwhm"] < 2.0)
        pred[f"output_shorter_than_pump_{v}_grid"] = bool(L[40]["flux_fwhm_grid"] < 2.0)
    out["predictions"] = pred
    out["checks"] = {"hermitian_within_4sigma": bool(all(v["z_max"] <= 4.0 for v in herm)),
                     "gain_scan_finite": bool(all(v["finite"] for v in out["gain"].values()))}
    out["photons_overshoot"] = {"hermitian": [min(v["photons_ratio"] for v in herm) - 1, max(v["photons_ratio"] for v in herm) - 1],
                                "phenomenological": [min(v["photons_ratio"] for k, v in out["cascade"].items() if k.endswith("_phenomenological")) - 1,
                                                     max(v["photons_ratio"] for k, v in out["cascade"].items() if k.endswith("_phenomenological")) - 1]}
    return out


# ------------------------------------------------------------------------------------------------------------
def pc8():
    d = _json("pc8.json")
    return {"status": "not run", "core_hours": 0.0,
            "reason": "RMT's semi-relativistic (Breit-Pauli) inner region needs R-matrix I, whose distribution needs a password "
                      "from its authors (HTTP 401; no public mirror; RMatrixII is LS-coupling only)",
            "field": {k: v for k, v in d.get("fields.json", {}).items() if not isinstance(v, (list, dict))}, "efield": d.get("EField.inp")}


# ------------------------------------------------------------------------------------------------------------
def _classify(mo_energy, tol=1e-5):
    e = np.asarray(mo_energy, float)
    return [{1: "a", 2: "e", 3: "t"}.get(int(np.sum(np.abs(e - x) < tol)), "?") for x in e]


def pc9():
    from ultrafastq.manybody.nuclear_motion import (
        HarmonicSurfaces,
        decoherence_times,
        harmonic_surfaces_from_scan,
        xy4_modes,
    )
    d = _json("pc9.json")
    h = d["hessian"]
    modes = xy4_modes(h["freq_cm"])

    def bc(r):
        lab = _classify(r["mo_energy"])
        nocc = int(np.sum(np.asarray(r["mo_energy"]) < 0))
        virt_a = [i for i in range(nocc, len(lab)) if lab[i] == "a"]
        a4, a5 = (virt_a + [None, None])[:2]
        B = [e for e, c in zip(r["excitation_ev"], r["character"]) if c[1] == a4 and lab[c[0]] == "t"]
        C = [e for e, c in zip(r["excitation_ev"], r["character"]) if c[1] == a5 and lab[c[0]] == "t"]
        return (float(np.mean(B)) if B else None), (float(np.mean(C)) if C else None), a4, a5, len(B), len(C)
    eom = {}
    for name in ("eom_q0", "eom_q0_avtz"):
        B, C, a4, a5, nB, nC = bc(d[name])
        eom[d[name]["basis"]] = {"B_ev": B, "C_ev": C, "gap_ev": C - B, "beat_fs": HFS / (C - B), "orbitals_4a1_5a1": [a4, a5],
                                 "B_states": nB, "C_states": nC, "in_bracket": bool(1.31 <= HFS / (C - B) <= 1.39)}
    d0 = d["eom_q0"]
    B0, C0, a4, a5, _, _ = bc(d0)
    lab0 = _classify(d0["mo_energy"])
    scan = {}
    for name in ("t2_bend", "e_bend", "a1_stretch", "t2_stretch"):
        rows = []
        for q in (-2.0, -1.0, 0.0, 1.0, 2.0):
            r = d0 if q == 0 else d[f"eom_{name}_q{q:+g}"]
            Bq = [e for e, c in zip(r["excitation_ev"], r["character"]) if c[1] == a4 and lab0[c[0]] == "t"]
            Cq = [e for e, c in zip(r["excitation_ev"], r["character"]) if c[1] == a5 and lab0[c[0]] == "t"]
            rows.append((q, r["e_ccsd"], float(np.mean(Bq)) / EV, float(np.mean(Cq)) / EV))
        scan[name] = {"Q": [r[0] for r in rows], "E": [[r[1], r[1] + r[2], r[1] + r[3]] for r in rows],
                      "freq_cm": d[f"eom_{name}_q+1"]["freq_cm"], "mode_index_run": d[f"eom_{name}_q+1"]["args"]["mode"]}
    names = sorted(scan)
    w0 = np.array([scan[k]["freq_cm"] * 4.556335252912e-6 for k in names])
    om, disp = np.zeros((2, len(names))), np.zeros((2, len(names)))
    for j, k in enumerate(names):
        Qd = np.asarray(scan[k]["Q"]) / math.sqrt(w0[j])
        fit = harmonic_surfaces_from_scan(Qd, np.asarray(scan[k]["E"]))
        om[:, j] = np.asarray(fit["omega"])[1:3]
        disp[:, j] = np.asarray(fit["displacement"])[1:3]
    surf = HarmonicSurfaces(np.array([B0, C0]) / EV, w0, om, disp)
    t = np.linspace(0.0, 80.0 / 0.02418884326585747, 4001)
    D = surf.overlap(0, 1, t)
    dt_ = decoherence_times(t * 0.02418884326585747, D)
    mm = {"modes": names, "beat_fs": dt_["beat_period"], "decoherence_fs": dt_["decoherence"],
          "revival_fs": None if dt_["revival"] is None or not np.isfinite(dt_["revival"]) else dt_["revival"],
          "min_overlap": float(np.min(np.abs(D))), "omega_ratio": (om / w0).tolist(), "displacement": disp.tolist()}
    mode_ok = {k: scan[k]["mode_index_run"] in modes[k]["indices"] for k in names}
    return {"eom": eom, "modes": {k: {**modes[k], "index_run": scan[k]["mode_index_run"], "run_index_has_the_symmetry": mode_ok[k]} for k in names},
            "multimode": mm, "hessian_energy": h["energy"],
            "checks": {"beat_in_bracket_avdz": eom["aug-cc-pvdz"]["in_bracket"], "beat_in_bracket_avtz": eom["aug-cc-pvtz"]["in_bracket"],
                       "bracket_between_the_bases": bool(min(eom["aug-cc-pvdz"]["beat_fs"], eom["aug-cc-pvtz"]["beat_fs"]) <= 1.31
                                                         and max(eom["aug-cc-pvdz"]["beat_fs"], eom["aug-cc-pvtz"]["beat_fs"]) >= 1.39),
                       "no_imaginary_frequency": bool(min(h["freq_cm"]) > 0),
                       "modes_by_symmetry": bool(all(mode_ok.values())),
                       "multimode_beat_in_bracket": bool(1.31 <= mm["beat_fs"] <= 1.39),
                       "decoherence_within_15fs": bool(mm["decoherence_fs"] is not None and mm["decoherence_fs"] <= 15.0),
                       "revival_in_40_55fs": bool(mm["revival_fs"] is not None and 40.0 <= mm["revival_fs"] <= 55.0)}}


# ---------------------------------------------------------------------------------------------- the merge reproduced
def _merge_agreement(out):
    with open(os.path.join(DATA, "summary_phase_c.json")) as f:
        m = json.load(f)
    pairs = {
        "pc1 He yield l8": (m["pc1"]["systems"]["He"]["library"]["8"]["yield"], out["pc1"]["systems"]["He"]["runs"]["8"]["yield"]),
        "pc1 N2 convergence": (m["pc1"]["systems"]["N2"]["library_convergence"]["yield_rel"], out["pc1"]["systems"]["N2"]["convergence"]["yield_rel"]),
        "pc1 CO hhg rms": (m["pc1"]["systems"]["CO"]["library_convergence"]["hhg_rms_db"], out["pc1"]["systems"]["CO"]["convergence"]["hhg_rms_db"]),
        "pc3 sfa 800 1e14": (m["pc3"]["sfa_share"]["800nm_1.00e+14"], out["pc3"]["sfa_share"]["800nm_1.00e+14"]),
        "pc4 dt dev": (m["pc4"]["dt_rel_dev"], out["pc4"]["dt_rel_dev"]),
        "pc5 gp h15_25 64": (m["pc5"]["design64"]["h15_25"]["gp"][0], out["pc5"]["design64"]["h15_25"]["gp"][0]),
        "pc5 direct ionization": (m["pc5"]["direct"]["ionization"], out["pc5"]["direct"]["ionization"]),
        "pc6 bond dev 64": (m["pc6"]["bond_rel_dev_64"], out["pc6"]["bond_rel_dev"]["64"]),
        "pc7 z_max n7 hermitian": (m["pc7"]["cascade"]["cascade_n7_hermitian"]["z_max"], out["pc7"]["cascade"]["cascade_n7_hermitian"]["z_max"]),
        "pc7 linker g40 grid fwhm": (m["pc7"]["linker"]["linker_g40_hermitian"]["spectrum_fwhm"], out["pc7"]["linker"]["linker_g40_hermitian"]["spectrum_fwhm_grid"]),
        "pc9 beat avdz": (m["pc9"]["eom_q0"]["beat_fs"], out["pc9"]["eom"]["aug-cc-pvdz"]["beat_fs"]),
        "pc9 decoherence": (m["pc9"]["multimode"]["decoherence_fs"], out["pc9"]["multimode"]["decoherence_fs"]),
    }
    dev = {k: (abs(b / a - 1) if a else abs(b)) for k, (a, b) in pairs.items()}
    verdicts = {"pc4 norm": (m["pc4"]["check_norm_at_most_1_plus_1e-5"], out["pc4"]["checks"]["norm_at_most_1_plus_1e-5"]),
                "pc5 emulated": (m["pc5"]["check_emulated_within_2sigma_64"], out["pc5"]["checks"]["emulated_within_2sigma_64"]),
                "pc7 hermitian": (m["pc7"]["check_hermitian_within_4sigma"], out["pc7"]["checks"]["hermitian_within_4sigma"]),
                "pc3 balance": (m["pc3"]["check_momentum_balance_1pct"], out["pc3"]["checks"]["momentum_balance_1pct"]),
                "pc6 bond": (m["pc6"]["check_bond_converged_1e-3"], out["pc6"]["checks"]["bond_converged_1e-3"]),
                "pc9 beat avdz": (m["pc9"]["eom_q0"]["check_beat_in_1.31_1.39fs"], out["pc9"]["checks"]["beat_in_bracket_avdz"])}
    return {"largest_relative_difference": max(dev.values()), "values": dev,
            "verdicts_equal": all(a == b for a, b in verdicts.values()), "merge_library": m["library"], "failed_checks": m["failed_checks"]}


def _run_totals():
    """The jobs and core-hours (sacct: JobID|JobName|State|ElapsedRaw|CPUTimeRAW|NCPUS) and its task lines."""
    jobs, cpu, states = 0, 0.0, {}
    with open(os.path.join(DATA, "sacct_phase_c_jobs.txt")) as f:
        for line in f:
            p = line.strip().split("|")
            if len(p) < 5 or not p[4].strip().isdigit():
                continue
            jobs += 1
            cpu += float(p[4])
            states[p[2].split()[0]] = states.get(p[2].split()[0], 0) + 1
    with open(os.path.join(DATA, "tasks.json")) as f:
        tasks = json.load(f)
    lines = tasks.get("tasks/tasks_phase_c_all.txt", {}).get("lines")
    return {"jobs": jobs, "core_hours": cpu / 3600.0, "states": states, "task_lines": lines,
            "returned": "2026-11-03", "library": "2.25.0", "cluster": "Princeton Della"}


def main():
    import ultrafastq
    out = {"library": ultrafastq.__version__, "runs": "The independent-code runs (docs/long_runs/2026-11-03_independent_codes/specification.md; library 2.25.0, returned 2026-11-03)"}
    for name, fn in (("pc1", pc1), ("pc2", pc2), ("pc3", pc3), ("pc4", pc4), ("pc5", pc5), ("pc6", pc6), ("pc7", pc7), ("pc8", pc8), ("pc9", pc9)):
        out[name] = fn()
        print(name, "done")
    out["merge"] = _merge_agreement(out)
    with open(os.path.join(DATA, "outputs.json")) as f:
        out["outputs"] = json.load(f)
    out["runs"] = _run_totals()
    text = json.dumps(out, indent=1, sort_keys=True, default=float)
    for path in (OUT, PACKAGED):
        with open(path, "w") as f:
            f.write(text + "\n")
    print("merge reproduced:", out["merge"]["verdicts_equal"], f"(largest relative difference {out['merge']['largest_relative_difference']:.1e})")


def update(names):
    """Recompute only the parts ``names`` (e.g. pc5) in the stored derived file."""
    with open(OUT) as f:
        out = json.load(f)
    for name in names:
        out[name] = globals()[name]()
        print(name, "done")
    text = json.dumps(out, indent=1, sort_keys=True, default=float)
    for path in (OUT, PACKAGED):
        with open(path, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--only":
        update(sys.argv[2:])
    else:
        main()
