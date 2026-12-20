"""The native 3D TDSE runs, R7-12 against R7-9's model: the (r, z, t) yields of the returned runs
paired with the peak-intensity model (``harmonic_rz.macroscopic_hhg``, propagated driver) on the same configurations and
shots, and the tests of where their difference for BSV comes from.

* Coherent drivers: the 24 configurations of the native 3D TDSE runs (argon, ppt_p, 0.5-2 I_sat, 1 and 10 mbar, -1, 0, +1 z_R), the
  -25 dB end (plateau band H11 .. N_c) of both models.
* The BSV ensemble: the 58 returned shots (0.5 I_sat, 10 mbar, +1 z_R) with their importance weights, through both
  models; the weighted ends and yields, and the share of the yields carried by shots whose cutoff lies beyond the
  Nyquist order of the (r, z, t) runs (160 samples per cycle: H80).
* Single-atom tests: the aliasing of the sources at 160 samples per cycle (against 640), and the pulse envelope (the
  Gaussian of the (r, z, t) model, intensity FWHM 7.8 fs, against the 8-cycle sin^2 pulse of the single-atom grid).
* The peak model with other single-atom grids (sin^2 and the Gaussian of the (r, z, t) model, at CEP 0 and averaged
  over four CEPs) and with the dipole phase at the emission intensity (``dipole_phase_intensity="emission"``): which of
  them moves its BSV end towards the (r, z, t) one.

About 40 minutes on two cores.  Output: docs/long_runs/2026-10-09_native_tdse3d/data/rzt_pairing.json.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "docs", "long_runs", "2026-10-09_native_tdse3d", "data")
AU_I = 3.50944758e16
AU_TIME = 2.4188843265857e-17
IP, OMEGA, ISAT = 0.5792, 0.057, 3.138e14                    # argon, ppt_p, 8 cycles (the R7-9/R7-12 workers)
W0 = 50e-6
ZR = np.pi * W0**2 / 800e-9
T0 = 7.8e-15 / (2 * np.sqrt(np.log(2))) / AU_TIME            # the Gaussian of the (r, z, t) model, intensity FWHM 7.8 fs
CEPS = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GRID_I = np.geomspace(1e13, 3e15, 24)


def _nc(intensity):
    return (IP + 3.17 * (intensity / AU_I) / (4 * OMEGA * OMEGA)) / OMEGA


def _band(h, s, q, half=1.0):
    m = (h > q - half) & (h < q + half)
    return float(np.trapezoid(s[m], h[m]))


def _atom(job):
    """One single-atom response: (intensity, cep, envelope) -> harmonics, spectrum, ionization."""
    from ultrafastq.media import GasJet
    intensity, cep, envelope = job
    E0 = np.sqrt(intensity / AU_I)
    med = GasJet(Ip=IP, depletion=True, rate_model="ppt_p")
    if envelope == "gaussian":
        tc = 4 * T0

        def fn(t):
            t = np.asarray(t, float)
            return E0 * np.exp(-(((t - tc) / T0) ** 2) / 2) * np.cos(OMEGA * (t - tc) + cep)
        r = med.response(E0, OMEGA, n_cycles=8 * T0 / (2 * np.pi / OMEGA), pts_per_cycle=300, field_fn=fn)
    else:
        r = med.response(E0, OMEGA, n_cycles=8.0, pts_per_cycle=300, cep=cep)
    return intensity, cep, np.asarray(r["harmonics"]), np.asarray(r["spectrum"]), float(r["ionization_fraction"])


def _grid(envelope, ceps, ex):
    rows = list(ex.map(_atom, [(I, c, envelope) for I in GRID_I for c in ceps]))
    h0 = rows[0][2]
    by = {}
    for I, _, h, s, ion in rows:
        by.setdefault(I, []).append((np.interp(h0, h, s), ion))
    return {"intensities": GRID_I, "harmonics": h0, "spectra": np.array([np.mean([x[0] for x in by[I]], axis=0) for I in GRID_I]),
            "eta_end": np.array([np.mean([x[1] for x in by[I]]) for I in GRID_I]),
            "eta_peak": np.array([np.mean([x[1] for x in by[I]]) for I in GRID_I]), "Ip": IP, "omega": OMEGA, "n_cycles": 8.0,
            "rate_model": "ppt_p"}


def main():
    from ultrafastq.media import GasJet
    from ultrafastq.propagation.harmonic_rz import macroscopic_hhg
    from ultrafastq.propagation.macroscopic_bsv import plateau_ends, single_atom_grid
    from ultrafastq.semiclassical.sfa import sfa_dipole_response
    S = json.load(open(os.path.join(DATA, "summary_round7.json")))
    runs = json.load(open(os.path.join(DATA, "raw", "r7_12_runs.json")))
    grid = single_atom_grid(GRID_I, Ip=IP, pts_per_cycle=300, rate_model="ppt_p", n_cycles=8.0)

    def peak_model(intensity, position, pressure, g=grid, **kw):
        r = macroscopic_hhg(g, I_peak_wcm2=intensity, w0=W0, jet_length=1e-3, jet_position=position * ZR, pressure_bar=pressure,
                            n_z=100, n_r=96, driver="propagated", **kw)
        return np.asarray(r["orders"], float), np.asarray(r["yield"], float)

    def end(o, y, mean):
        return float(plateau_ends(o, y, mean, Ip=IP, omega=OMEGA)[25.0])

    out = {"coherent": [], "settings": {"grid": "single_atom_grid(geomspace(1e13, 3e15, 24), ppt_p, 300 samples per cycle, 8 cycles)",
                                       "peak_model": "macroscopic_hhg(driver='propagated', n_z=100, n_r=96)", "w0_m": W0,
                                       "jet_length_m": 1e-3}}
    for row in S["r7_12"]["coherent"]:
        o, y = peak_model(row["intensity"], row["position"], row["pressure"])
        m = o <= max(row["orders"])
        out["coherent"].append({"intensity": row["intensity"], "pressure_bar": row["pressure"], "position_zR": row["position"],
                                "end_rzt": end(np.asarray(row["orders"], float), np.asarray(row["yield"]), row["intensity"]),
                                "end_peak_model": end(o[m], y[m], row["intensity"])})
    shots = sorted([r for r in runs if r["node"] >= 0], key=lambda r: r["intensity"])
    orders = np.asarray(shots[0]["orders"], float)
    Yr = np.array([r["yield"] for r in shots], float)
    w = np.array([r["weight"] for r in shots], float)
    I = np.array([r["intensity"] for r in shots], float)
    mr = w @ Yr / w.sum()

    def ensemble(**kw):
        Yp = np.array([np.interp(orders, *peak_model(r["intensity"], r["position"], r["pressure"], **kw)) for r in shots])
        mp = w @ Yp / w.sum()
        return mp, {"end": end(orders, mp, 0.5 * ISAT),
                    "yield_ratio_rzt_over_model": {f"H{q}": float(mr[list(orders).index(q)] / mp[list(orders).index(q)]) for q in (21, 31, 41, 51, 61)}}
    mp, _ = ensemble()
    bright = _nc(I) > 80.0
    share = (w[bright, None] * Yr[bright]).sum(0) / (w[:, None] * Yr).sum(0)
    out["bsv"] = {"shots": len(shots), "mean_over_isat": 0.5, "pressure_bar": shots[0]["pressure"], "position_zR": shots[0]["position"],
                  "end_rzt": end(orders, mr, 0.5 * ISAT), "end_peak_model": end(orders, mp, 0.5 * ISAT),
                  "yield_ratio_rzt_over_peak": {f"H{q}": float(mr[list(orders).index(q)] / mp[list(orders).index(q)]) for q in (21, 41, 61, 77)},
                  "bright_shots": int(bright.sum()), "bright_weight_share": float(w[bright].sum() / w.sum()),
                  "bright_yield_share": {f"H{q}": float(share[list(orders).index(q)]) for q in (21, 41, 61)},
                  "intensity_range_wcm2": [float(I.min()), float(I.max())]}

    alias = []
    for intensity in (3.0e14, 1.0e15, 3.0e15):
        yl = {}
        for ppc in (160, 640):
            r = sfa_dipole_response(np.sqrt(intensity / AU_I), OMEGA, IP, n_cycles=8.0, pts_per_cycle=ppc, depletion=True, rate_model="ppt_p")
            yl[ppc] = [_band(np.asarray(r["harmonics"]), np.asarray(r["spectrum"]), q, 0.5) for q in (21, 41, 61, 77)]
        alias.append({"intensity": intensity, "ratio_160_over_640": dict(zip(("H21", "H41", "H61", "H77"), (np.array(yl[160]) / np.array(yl[640])).tolist()))})
    out["aliasing_single_atom"] = alias
    tw = np.linspace(-4 * T0, 4 * T0, 97)
    n_cyc = (tw[-1] - tw[0]) / (2 * np.pi / OMEGA)
    med = GasJet(Ip=IP, depletion=True, rate_model="ppt_p")
    env_rows = []
    for intensity in (3.0e14, 1.0e15, 3.0e15):
        E0 = np.sqrt(intensity / AU_I)
        env = E0 * np.exp(-((tw / T0) ** 2) / 2)

        def fn(tt, env=env):
            tt = np.asarray(tt, float)
            return np.interp(tt, tw - tw[0], env) * np.cos(OMEGA * tt)
        res = {}
        for name, r in (("gaussian", med.response(E0, OMEGA, n_cycles=n_cyc, pts_per_cycle=320, field_fn=fn)),
                        ("sin2_8c", med.response(E0, OMEGA, n_cycles=8.0, pts_per_cycle=320))):
            h, s = np.asarray(r["harmonics"]), np.asarray(r["spectrum"])
            res[name] = {"H41_over_H21": _band(h, s, 41) / _band(h, s, 21), "H61_over_H21": _band(h, s, 61) / _band(h, s, 21),
                         "ionization": float(r.get("ionization_fraction", np.nan))}
        env_rows.append({"intensity": intensity, **res})
    out["envelope_single_atom"] = env_rows

    variants = {}
    with ProcessPoolExecutor(int(os.environ.get("UFQ_WORKERS", "2"))) as ex:
        for label, envelope, ceps in (("sin2_4cep", "sin2", CEPS), ("gaussian_cep0", "gaussian", (0.0,)), ("gaussian_4cep", "gaussian", CEPS)):
            variants[label] = ensemble(g=_grid(envelope, ceps, ex))[1]
            print(label, variants[label], flush=True)
    variants["sin2_cep0_emission_phase"] = ensemble(dipole_phase_intensity="emission")[1]
    variants["sin2_cep0"] = {"end": out["bsv"]["end_peak_model"],
                             "yield_ratio_rzt_over_model": {f"H{q}": float(mr[list(orders).index(q)] / mp[list(orders).index(q)]) for q in (21, 31, 41, 51, 61)}}
    out["peak_model_grids"] = variants
    import ultrafastq
    out["library"] = ultrafastq.__version__
    json.dump(out, open(os.path.join(DATA, "rzt_pairing.json"), "w"), indent=1)
    print("written", os.path.join(DATA, "rzt_pairing.json"))


if __name__ == "__main__":
    main()
