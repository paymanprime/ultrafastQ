# SPDX-License-Identifier: MIT
"""The atom and medium engines: the computations behind their records engines_*, the consistency cells of their
rungs, the SM section and its figures. Each part writes src/ultrafastq/benchmarks/data/engines/<part>.json, which the
records, the consistency matrix (hierarchy.consistency), paper/gen_numbers.py (write_engines_atoms)
reads.

    python docs/engine_numbers_atoms_media.py [part ...]      # default: all parts, sub-parts before the parts that read them

Parts (work package): ``pearcey``, ``qrs_molecular``, ``irecs``, ``source3d``, ``manybody``, ``orbits_tdse3d``, ``orbits_argon``, ``orbits``, ``nondipole``, ``sampling``, ``response_table``, ``sources_protocol``, ``uppe``, ``thick``, ``dephasing_excitonic``, ``stochastic``, ``adapters``.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
PKG = ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "engines"
AU_EV = 27.211386245988
AU_FS = 0.02418884326585747


def _w(nm):
    return 1239.84193 / nm / AU_EV


def _E0(I):
    return float(np.sqrt(I / 3.50944758e16))


# ----------------------------------------------------------------------------------- pearcey
def _pearcey_c4b(field, Ip, q, seed, label) -> dict:
    """Cell uniform-sfa-two-colour-cusp at one field: the uniform cluster and the plain sum against the grid lines over
    the orders q."""
    from ultrafastq.semiclassical.two_colour import cusp_comparison, line_deviations
    c = cusp_comparison(field, Ip, q, seed)
    Y = c["Y"].real
    dev = {k: line_deviations(q, c[k], c["grid"]) for k in ("uniform", "leading", "spa")}
    flagged = ~np.isfinite(c["ambiguity"])
    four = int(q[flagged].min()) if flagged.any() else None
    windows = {"cusp": (np.abs(Y) <= 2.0) & ~flagged, "away": (Y < -2.0) & (q >= q[0] + 2) & ~flagged,
               "above": (Y > 2.0) & ~flagged & (q <= q[-1] - 2)}
    stats = {}
    for name, sel in windows.items():
        stats[name] = {k: {"rms": float(np.sqrt(np.mean(v[sel] ** 2))), "max": float(np.max(v[sel])), "n": int(sel.sum()),
                           "q_lo": int(q[sel].min()), "q_hi": int(q[sel].max())} for k, v in dev.items()} if sel.any() else None
    amb = c["ambiguity"][windows["cusp"]]
    up = np.nonzero((Y[:-1] < 0) & (Y[1:] >= 0))[0]
    crossing = float(q[up[0]] - Y[up[0]] / (Y[up[0] + 1] - Y[up[0]])) if up.size else None
    at = "none" if crossing is None else f"{crossing:.2f}"
    print(f"C4b {label}: U_p/omega {field.Up / field.omega:.1f}; cusp uniform rms {stats['cusp']['uniform']['rms']:.3f}, "
          f"plain {stats['cusp']['spa']['rms']:.3f}; away {stats['away']['uniform']['rms']:.3f}; Y = 0 at q = {at}; "
          f"fourth saddle from {four}", flush=True)

    def clean(a):
        return [None if not np.isfinite(x) else float(x) for x in np.asarray(a, float)]
    return {"label": label, "E1": field.E1, "omega": field.omega, "ratio": field.ratio, "phase": field.phase, "Ip": Ip,
            "Up_over_omega": field.Up / field.omega, "orders": [int(x) for x in q], "seed_order": seed,
            "X": clean(c["X"].real), "Y": clean(Y), "uniform_dev": clean(dev["uniform"]), "leading_dev": clean(dev["leading"]),
            "spa_dev": clean(dev["spa"]), "grid_db": clean(10 * np.log10(np.abs(c["grid"]) ** 2)),
            "flagged": [bool(x) for x in flagged], "cusp_ambiguity_max": float(np.max(amb)) if amb.size else None,
            "four_saddles_from": four, "y_zero_crossing": crossing, "edge": c["edge"], "birth_window": c["birth_window"],
            "tau_max": c["tau_max"], **stats}


def _pearcey_scipy():
    """scipy's quad, airy and gamma, imported apart from the library (one import block per function)."""
    from scipy.integrate import quad
    from scipy.special import airy, gamma
    return quad, airy, gamma


def part_pearcey() -> dict:
    from ultrafastq.semiclassical.pearcey import pearcey, thimble_integral, uniform_three_saddle
    from ultrafastq.semiclassical.two_colour import TwoColourField, classical_cusp
    quad, airy, gamma = _pearcey_scipy()

    def cauchy(fun, z0, r, n, k_max):
        th = 2 * np.pi * np.arange(n) / n
        F = fun(z0 + r * np.exp(1j * th))
        return [complex(np.mean(F * np.exp(-1j * k * th))) * math.factorial(k) / r**k for k in range(k_max + 1)]

    def equations(fun, x0, y0, r, n):
        dx = cauchy(lambda z: fun(z, y0 + 0 * z), x0, r, n, 2)
        dy = cauchy(lambda z: fun(x0 + 0 * z, z), y0, r, n, 3)
        P, Px, Pxx, Py, Pyy, Pyyy = dy[0], dx[1], dx[2], dy[1], dy[2], dy[3]
        scale = max(abs(P), abs(Px), abs(4 * Pyyy), abs(x0 * Py), abs(4 * Pxx), abs(y0 * P))
        return max(abs(Px + 1j * Pyy), abs(4 * Pyyy - 2 * x0 * Py - 1j * y0 * P),
                   abs(4 * Pxx + 2j * x0 * Px + 1j * y0 * Py + 1j * P)) / scale
    out: dict = {}
    chk: dict = {}
    p00, px00 = 0.5 * gamma(0.25) * np.exp(1j * np.pi / 8), 0.5j * gamma(0.75) * np.exp(3j * np.pi / 8)
    chk["origin"] = float(max(max(abs(P - p00), abs(Px - px00), abs(Py))
                              for P, Px, Py in (pearcey(0.0, 0.0, derivatives=True, method=m) for m in ("quad", "series", "thimble"))))
    rng = np.random.default_rng(7)
    eqs = []
    for _ in range(5):
        x0, y0 = complex(rng.uniform(-3, 3), rng.uniform(-1, 1)), complex(rng.uniform(-3, 3), rng.uniform(-1, 1))
        eqs.append(equations(lambda x, y: pearcey(x, y, method="quad"), x0, y0, 0.6, 48))
    chk["equations"] = float(max(eqs))
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-7, 7, 30), rng.uniform(-11, 11, 30)
    s = np.linspace(-6, 6, 2001)[None, :]
    keep = np.max(-s**4 - x[:, None] * s**2 / np.sqrt(2) - y[:, None] * s * np.sin(np.pi / 8), axis=1) <= 7.0
    chk["quad_vs_thimble"] = float(max(np.max(np.abs(a - b)) for a, b in zip(pearcey(x[keep], y[keep], derivatives=True, method="thimble"),
                                                                           pearcey(x[keep], y[keep], derivatives=True, method="quad"))))
    chk["quad_vs_thimble_n"] = int(keep.sum())
    chk["airy"] = float(max(abs(thimble_integral([0, xa, 0, 1 / 3])["value"] / (2 * np.pi) - airy(xa)[0]) / abs(airy(xa)[0])
                            for xa in (-6.0, -1.5, -0.2, 0.0, 0.4, 1.0, 3.0, 1.0 + 1.0j)))
    print(f"Pearcey: origin {chk['origin']:.1e}, equations {chk['equations']:.1e}, quad vs thimble {chk['quad_vs_thimble']:.1e}, "
          f"Airy {chk['airy']:.1e}", flush=True)
    w8 = np.exp(1j * np.pi / 8)
    large = 0.0
    for xx, yy in ((-25.0, 49.0), (-20.0, 5.0), (-12.0, 3.0)):
        t1, _, t3 = np.sort(np.roots([4.0, 0.0, 2 * xx, yy]).real)

        def S(t, xx=xx, yy=yy):
            return t**4 + xx * t**2 + yy * t
        ref = (quad(lambda u: np.exp(1j * S(t3 + u * w8)) * w8, 0, 8, complex_func=True, limit=400, epsabs=1e-13)[0]
               + quad(lambda u: np.exp(1j * S(t1 - u * w8)) * w8, 0, 8, complex_func=True, limit=400, epsabs=1e-13)[0]
               + quad(lambda t: np.exp(1j * S(t)), t1, t3, complex_func=True, limit=2000, epsabs=1e-13, epsrel=1e-13)[0])
        large = max(large, abs(thimble_integral([0, yy, xx, 0, 1])["value"] - ref))
    chk["large"] = float(large)
    chk["large_equations"] = float(equations(lambda a, b: pearcey(a, b, method="thimble"), 14.0, -70.0, 0.3, 24))
    lam = np.array([5.0, 50.0, 400.0])
    quart = 0.0
    for a, b in ((-1.0, 0.2), (0.0, 0.0), (0.5, -0.3), (-1.0, 0.0)):
        u = uniform_three_saddle(lambda t, a=a, b=b: t**4 / 4 + a * t**2 / 2 + b * t, lambda t: 1 + 0.3 * t,
                                 np.roots([1.0, 0.0, a, b]), lam, order=1, spa=False)
        ex = np.array([r["value"] for r in thimble_integral(np.outer(lam, [0, b, a / 2, 0, 0.25]), [1, 0.3], ascent=False)])
        quart = max(quart, float(np.max(np.abs(u["uniform"] - ex) / np.abs(ex))))
    chk["quartic"] = quart
    print(f"thimbles at large arguments {chk['large']:.1e} (equations {chk['large_equations']:.1e}); quartic {quart:.1e}", flush=True)
    pts = ((-4.0, 1.0), (-2.0, 2.0), (0.0, 0.0), (1.0, -1.0), (-3.0, 2.8))
    rates = {"lam": [40.0, 160.0, 640.0], "order0": [], "order1": [], "spa_near_caustic": [], "spa_inside": []}
    for lm in rates["lam"]:
        ab = [(X0 / np.sqrt(lm), Y0 / (np.sqrt(2) * lm**0.75)) for X0, Y0 in pts]
        exact = thimble_integral(np.array([lm * np.array([0.0, b, a / 2, 0.0, 0.25, 0.05]) for a, b in ab]), [1, 0.3], ascent=False)
        e0, e1 = [], []
        for (X0, Y0), (a, b), th in zip(pts, ab, exact):
            r = np.roots([0.25, 1.0, 0.0, a, b])
            ref = th["value"] - th["contributions"][int(np.argmin(np.abs(th["saddles"] + 4.0)))]
            u = uniform_three_saddle(lambda t, a=a, b=b: t**4 / 4 + a * t**2 / 2 + b * t + 0.05 * t**5, lambda t: 1 + 0.3 * t,
                                     r[np.argsort(np.abs(r))][:3], lm, order=1)
            e0.append(abs(u["leading"][0] - ref) / abs(ref))
            e1.append(abs(u["uniform"][0] - ref) / abs(ref))
            if (X0, Y0) == (-2.0, 2.0):
                rates["spa_near_caustic"].append(float(abs(u["spa"][0] - ref) / abs(ref)))
            if (X0, Y0) == (-4.0, 1.0):
                rates["spa_inside"].append(float(abs(u["spa"][0] - ref) / abs(ref)))
        rates["order0"].append(float(max(e0)))
        rates["order1"].append(float(max(e1)))
    chk["rates"] = rates
    print("cusp rates: order 0 " + ", ".join(f"{v:.2e}" for v in rates["order0"]) + "; order 1 "
          + ", ".join(f"{v:.2e}" for v in rates["order1"]), flush=True)
    out["checks"] = chk
    cusps = [classical_cusp(0.5, 2.0, 2.1), classical_cusp(0.5, 2.15, 2.25)]
    out["classical_cusps"] = cusps
    print("classical cusps: " + "; ".join(f"phase {c['phase']:.4f}, birth {c['birth_phase']:.3f}, E/Up {c['return_energy_over_Up']:.4f}"
                                          for c in cusps), flush=True)
    q = np.arange(250, 301)
    E1 = float(np.sqrt(2e14 / 3.50944758e16))
    main = _pearcey_c4b(TwoColourField(E1, 1239.84193 / 2000 / AU_EV, 0.5, 2.0621), 0.5, q, 286.0, "2000 nm, 2e14 W/cm^2")
    low = _pearcey_c4b(TwoColourField(float(np.sqrt(1e14 / 3.50944758e16)), 1239.84193 / 2520 / AU_EV, 0.5, 2.0621), 0.5, q, 286.0,
                       "2520 nm, 1e14 W/cm^2")
    out["c4b"], out["c4b_low_field"], out["c4b_tolerance"] = main, low, 0.15
    sel = [i for i, v in enumerate(main["orders"]) if 252 <= v <= 298]
    out["figure"] = {"orders": [main["orders"][i] for i in sel],
                     "uniform": [None if main["flagged"][i] else main["uniform_dev"][i] for i in sel],
                     "spa": [main["spa_dev"][i] for i in sel], "cusp_lo": main["cusp"]["uniform"]["q_lo"],
                     "cusp_hi": main["cusp"]["uniform"]["q_hi"], "four_saddles_from": main["four_saddles_from"],
                     "tolerance": 0.15, "wavelength_nm": 2000}
    return out


# ----------------------------------------------------------------------------- qrs_molecular
def _qrs_molecular_scipy():
    """scipy's brentq, imported apart from the library (one import block per function)."""
    from scipy.optimize import brentq
    return brentq


def _qrs_molecular_pyscf_sigma_g(R: float):
    """The sigma_g of H2+ at R from PySCF (ROHF, aug-cc-pVTZ, exact for one electron within the basis), or None."""
    try:
        from pyscf import gto, scf
    except ImportError:
        return None
    mol = gto.M(atom=f"H 0 0 {R / 2}; H 0 0 {-R / 2}", unit="Bohr", charge=1, spin=1, basis="aug-cc-pvtz", verbose=0)
    mf = scf.ROHF(mol).run()
    return mol, mf.mo_coeff[:, 0], float(mf.e_tot - mol.energy_nuc())


def part_qrs_molecular() -> dict:
    from ultrafastq.semiclassical import qrs_molecular as qm
    from ultrafastq.semiclassical.qrs import qrs_factor, qrs_response
    from ultrafastq.semiclassical.saddlepoint import classical_return_map, quantum_orbits
    from ultrafastq.semiclassical.sfa import adk_rate_absolute
    from ultrafastq.tdse3d.continuum import continuum_grid
    from ultrafastq.tdse3d.molecular_spectra import gated_burst
    from ultrafastq.tdse3d.potentials import Coulomb
    brentq = _qrs_molecular_scipy()
    out: dict = {}
    w, q, th = 0.057, np.arange(11.0, 41.0, 4.0), np.linspace(0.05, 3.0, 7)
    # cell qrs-sfa-identity for molecules: the plane-wave identity
    chans = [qm.Channel(qm.two_centre_orbital(2.0, 0.6, parity="g", radial="gaussian"), 0.6, name="Gaussian sigma_g"),
             qm.Channel(qm.two_centre_orbital(2.2, 1.1, parity="u", angular="px", radial="slater"), 0.8, name="Slater pi_u")]
    rows = []
    for c in chans:
        for form in ("length", "velocity"):
            f = qm.molecular_qrs_factor(c, q, w, th, qm.plane_wave_dipole_function(c.orbital, form=form, Ip=c.Ip), form=form)
            rows.append({"channel": c.name, "form": form, "max": float(np.max(np.abs(f["C"][f["above"]] - 1))),
                         "harmonics_above": int(f["above"].sum())})
    resp = qm.multichannel_response(chans, q, w, _E0(2e14), th, dipoles=[qm.plane_wave_dipole_function(c.orbital) for c in chans])
    out["c5_identity"] = {"max": max(r["max"] for r in rows), "rows": rows, "tolerance": 1e-14, "orientations": len(th),
                          "harmonics": [float(x) for x in q],
                          "response_max": float(np.max(np.abs(resp["D"] - resp["D_sfa"])) / np.max(np.abs(resp["D_sfa"])))}
    print(f"qrs-sfa-identity: max |C - 1| {out['c5_identity']['max']:.1e}, response {out['c5_identity']['response_max']:.1e}", flush=True)
    # the atomic limit: hydrogen 1s with the exact Coulomb continuum against qrs.qrs_factor and qrs.qrs_response
    grid = continuum_grid(Coulomb(1.0), q * w - 0.5, lmax=1)
    h1s = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), 1.0, "s", "slater")])
    ex = qm.atomic_exact_dipole(Coulomb(1.0), 1, 0, grid=grid)
    thh = [0.0, 0.7, 2.0]
    fm = qm.molecular_qrs_factor(qm.Channel(h1s, 0.5), q, w, thh, ex)
    fa = qrs_factor(Coulomb(1.0), 1, 0, q, w, Ip=0.5, grid=grid)
    r1 = qm.multichannel_response([qm.Channel(h1s, 0.5)], q, w, _E0(2e14), thh, dipoles=[ex])
    ref = qrs_response(q, r1["D_sfa"][:, 0], w, Coulomb(1.0), 1, 0, Ip=0.5, grid=grid)["spectrum"]
    out["atomic_limit"] = {"max": float(np.max(np.abs(fm["C"] / fa["C"][:, None] - 1))), "tolerance": 1e-10,
                           "response_max": float(np.max(np.abs(r1["D"] / ref[:, None] - 1))),
                           "abs_C": [float(x) for x in np.abs(fa["C"])], "harmonics": [float(x) for x in q]}
    print(f"atomic limit: {out['atomic_limit']['max']:.1e} (response {out['atomic_limit']['response_max']:.1e})", flush=True)
    # the two-centre interference conditions
    zeros, worst = [], 0.0
    R = 2.0
    for radial, a in (("gaussian", 0.6), ("slater", 1.2)):
        gr = (lambda k, a=a: -k / (2 * a)) if radial == "gaussian" else (lambda k, a=a: -4 * k / (k * k + a * a))
        for parity in ("g", "u"):
            orb = qm.two_centre_orbital(R, a, parity=parity, radial=radial)
            for t in (0.0, 0.4, 0.8):
                Rp = R * math.cos(t)
                zl = float(qm.dipole_zeros(orb, t, (0.05, 3.8 * np.pi / Rp), form="length")[0])
                zv = float(qm.dipole_zeros(orb, t, (0.05, 3.8 * np.pi / Rp), form="velocity", Ip=0.6)[0])
                if parity == "g":
                    x0 = brentq(lambda x: math.sin(x) - 2 * gr(2 * x / Rp) / Rp * math.cos(x), np.pi / 2 + 1e-12, np.pi - 1e-12,
                                xtol=1e-15)
                    xv = np.pi / 2
                else:
                    x0 = brentq(lambda x: 2 * gr(2 * x / Rp) / Rp * math.sin(x) + math.cos(x), 1e-9, np.pi / 2 - 1e-12, xtol=1e-15)
                    xv = np.pi
                worst = max(worst, abs(zl - 2 * x0 / Rp), abs(zv * Rp - 2 * xv))
                zeros.append({"radial": radial, "a": a, "parity": parity, "theta": t, "k_length": zl, "k_length_closed": 2 * x0 / Rp,
                              "k_velocity": zv, "kRcos_length_over_pi": zl * Rp / np.pi, "kRcos_velocity_over_pi": zv * Rp / np.pi})
    out["zeros"] = {"max": float(worst), "rows": zeros, "R": R}
    g0 = [z for z in zeros if z["radial"] == "gaussian" and z["parity"] == "g" and z["theta"] == 0.0][0]
    print(f"interference zeros: largest deviation {worst:.1e}; Gaussian sigma_g at theta = 0: length kR/pi "
          f"{g0['kRcos_length_over_pi']:.4f}, velocity {g0['kRcos_velocity_over_pi']:.4f}", flush=True)
    # MO-ADK against Landau-Lifshitz
    out["mo_adk_max"] = max(float(np.max(np.abs(qm.mo_adk_rate(F, 0.5, {(0, 0): 2.0}, [0.0, 1.0, 2.5])
                                               / adk_rate_absolute(np.array([F]), 0.5) - 1))) for F in (0.03, 0.05, 0.1))
    # two channels with constant dipoles: the minima of the interference
    E0b, wl = 0.0534, 0.0285                                     # 1e14 W/cm^2, 1600 nm (as the check)
    Up = E0b**2 / (4 * wl * wl)
    dummy = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), 1.0, "s")])
    consts = [lambda k, t: np.ones((np.size(k), np.size(t))), lambda k, t: 0.6 * np.exp(0.4j) * np.ones((np.size(k), np.size(t)))]
    qg = np.linspace(0.9 / wl, (0.5 + 2.5 * Up) / wl, 3001)
    r2 = qm.multichannel_response([qm.Channel(dummy, 0.5), qm.Channel(dummy, 0.9)], qg, wl, E0b, [0.3], dipoles=consts)
    expected = []
    for n in range(20):
        tn = (0.4 + (2 * n + 1) * np.pi) / 0.4
        if r2["tau"][1] < tn < r2["tau"][-1]:
            eps = brentq(lambda e, tn=tn: float(qm.return_phases([e])["omega_tau"][0]) - wl * tn, 1e-9, 2.6, xtol=1e-15)
            expected.append((Up * eps + 0.5) / wl)
    found = qm.minimum_positions(qg, np.abs(r2["D"][:, 0]) ** 2)
    out["two_channel"] = {"found": [float(x) for x in found], "expected": [float(x) for x in expected],
                          "max": float(np.max(np.abs(found - np.array(expected)))), "tolerance": 1e-4, "omega": wl, "E0": E0b,
                          "spacing": float(qg[1] - qg[0])}
    print(f"two channels: minima {', '.join(f'{x:.4f}' for x in found)}; deviation {out['two_channel']['max']:.1e}", flush=True)
    # the channel phase is the first-order change of the SFA action (short quantum orbit, argon, 800 nm, 2e14 W/cm^2, H23)
    E0a, Ip, qq = _E0(2e14), 0.5792, 23.0
    rmap = classical_return_map()

    def phase(Ipv):
        o = [o for o in quantum_orbits(E0a, w, Ipv, qq, rmap) if o["label"] == "short"][0]
        t, tp, p = o["t_rec"], o["t_ion"], o["p"]
        al = (E0a / w**2) * (np.cos(w * t) - np.cos(w * tp))
        S = (0.5 * p * p * (t - tp) + p * al + Ipv * (t - tp)
             + 0.5 * (E0a / w) ** 2 * ((t - tp) / 2 - (np.sin(2 * w * t) - np.sin(2 * w * tp)) / (4 * w)))
        return qq * w * t - S, t - tp
    _, tau = phase(Ip)
    errs = [float(abs((phase(Ip + dd)[0] - phase(Ip - dd)[0]) / (2 * dd) + tau) / abs(tau)) for dd in (2e-4, 1e-4)]
    tcl = float(qm.excursion_time(np.array([qq * w - Ip]), E0a**2 / (4 * w * w), w)[0])
    out["action"] = {"errors": errs, "deltas": [2e-4, 1e-4], "ratio": errs[0] / errs[1], "tau_quantum": float(tau.real),
                     "tau_classical": tcl, "harmonic": qq, "Ip": Ip}
    print(f"action derivative: {errs[0]:.1e}, {errs[1]:.1e} (ratio {errs[0] / errs[1]:.2f}); tau quantum {tau.real:.3f}, "
          f"classical {tcl:.3f}", flush=True)
    # orientation averages: polynomials and the isotropic j0 form factor
    pol = abs(qm.orientation_average(lambda t: np.cos(t) ** 4, lambda gm: np.cos(gm) ** 2, n_theta=8)["parallel"] - 3 / 7)
    for al_ in (0.3, 1.0, np.pi / 2):
        ra = qm.orientation_average(lambda t: np.cos(t) ** 2, lambda gm: np.cos(gm) ** 2, n_theta=8, pump_probe_angle=al_, n_phi=8,
                                    perpendicular=lambda t: np.sin(t) * np.cos(t))
        c = math.cos(al_)
        r5 = qm.orientation_average(lambda t: np.cos(t) ** 4, lambda gm: np.cos(gm) ** 4, n_theta=5, pump_probe_angle=al_, n_phi=9)
        pol = max(pol, abs(ra["parallel"] - (1 + 2 * c * c) / 5), abs(ra["perpendicular"] - 0.4 * math.sin(al_) * c),
                  abs(r5["parallel"] - (9 + 72 * c * c + 24 * c**4) / 189))
    a_, Rj, Ipj = 0.6, 2.0, 0.6
    qi = np.arange(15.0, 110.0, 0.02)
    ar = qm.aligned_response([qm.Channel(qm.two_centre_orbital(Rj, a_, parity="g", radial="gaussian"), Ipj)], qi, w, _E0(2e14),
                             lambda gm: np.ones_like(gm), form="velocity")
    kk = np.sqrt(2 * (qi * w - Ipj))
    N, na = 1 / math.sqrt(2 + 2 * math.exp(-a_ * Rj * Rj / 2)), (2 * a_ / np.pi) ** 0.75
    j0 = (1j * kk * (2 * np.pi) ** -1.5 * 2 * N * na * (np.pi / a_) ** 1.5 * np.exp(-kk * kk / (4 * a_)) * np.sinc(kk * Rj / (2 * np.pi))
          / (kk * kk / 2 + Ipj))
    qz = (Ipj + 0.5 * (2 * np.pi / Rj) ** 2) / w
    out["orientation"] = {"polynomial_max": float(pol), "j0_max": float(np.max(np.abs(ar["parallel"] - j0)) / np.max(np.abs(j0))),
                          "j0_zero_order": float(qz), "j0_minimum_offset": float(np.min(np.abs(ar["minima"] - qz)))}
    print(f"orientation averages: polynomials {pol:.1e}; isotropic j0 {out['orientation']['j0_max']:.1e}, minimum within "
          f"{out['orientation']['j0_minimum_offset']:.1e} orders of kR = 2 pi", flush=True)
    # H2+: the stored 3D run (gated single trajectory) against the plane-wave zeros
    g = np.load(ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "h2plus" / "h2plus_r2_gated.npz")
    Iph, Rh, wh, E0h = -float(g["energy_molecule"]), float(g["R"]), float(g["omega"]), float(g["E0"])
    tdse, curves = {}, {}
    for gate in (0.95, 0.90):
        om, Bm = gated_burst(g["t"], g["dipole_molecule"], wh, E0h, gate)
        _, Ba = gated_burst(g["t"], g["dipole_atom"], wh, E0h, gate)
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log(np.abs(Bm) ** 2 / np.abs(Ba) ** 2)
        k = max(1, int(0.05 / (om[1] - om[0])))
        sm = np.convolve(lr, np.ones(k) / k, mode="same")
        band = (om >= 1.0) & (om <= 2.6)
        i = int(np.flatnonzero(band)[np.argmin(sm[band])])
        tdse[f"{gate:.2f}"] = {"minimum": float(om[i]), "depth": float(np.exp(np.median(sm[band]) - sm[i])),
                               "band_median_ln": float(np.median(sm[band]))}
        curves[gate] = (om, sm)
    orb = qm.two_centre_orbital(Rh, 1.0, parity="g", radial="slater")
    pred = {}
    for form in ("velocity", "length"):
        k0 = float(qm.dipole_zeros(orb, 0.0, (0.3, 4.0), form=form, Ip=Iph, n_scan=300)[0])
        pred[form] = {"k_zero": k0, "k_R_over_pi": k0 * Rh / np.pi, "omega_sfa": k0 * k0 / 2 + Iph, "omega_k_sqrt2w": k0 * k0 / 2}
    ps = _qrs_molecular_pyscf_sigma_g(Rh)
    pyscf_pred = None
    if ps is not None:
        pyscf_pred = {"e_electronic": ps[2]}
        for form in ("velocity", "length"):
            k0 = float(qm.dipole_zeros(qm.PySCFOrbital(ps[0], ps[1]), 0.0, (0.3, 4.0), form=form, Ip=Iph, n_scan=300)[0])
            pyscf_pred[form] = {"k_zero": k0, "k_R_over_pi": k0 * Rh / np.pi, "omega_sfa": k0 * k0 / 2 + Iph,
                                "omega_k_sqrt2w": k0 * k0 / 2}
    cutoff = Iph + 3.1731 * E0h**2 / (4 * wh * wh)
    out["h2plus"] = {"tdse": tdse, "lcao_slater_1s": pred, "pyscf_aug_cc_pvtz": pyscf_pred, "Ip": Iph, "R": Rh, "omega": wh,
                     "E0": E0h, "intensity_wcm2": float(g["intensity_wcm2"]), "classical_cutoff": float(cutoff),
                     "difference": float(pred["velocity"]["omega_sfa"] - tdse["0.95"]["minimum"])}
    print(f"H2+: 3D minimum {tdse['0.95']['minimum']:.4f} a.u. (0.90 T: {tdse['0.90']['minimum']:.4f}); plane-wave zeros "
          f"(SFA momentum) velocity {pred['velocity']['omega_sfa']:.4f}, length {pred['length']['omega_sfa']:.4f}; k = sqrt(2 w): "
          f"{pred['velocity']['omega_k_sqrt2w']:.4f}, {pred['length']['omega_k_sqrt2w']:.4f}", flush=True)
    om, sm = curves[0.95]
    sel = (om >= 0.9) & (om <= 3.6)
    db = 10 / math.log(10) * (sm[sel] - tdse["0.95"]["band_median_ln"])
    i_min = int(np.argmin(np.abs(om[sel] - tdse["0.95"]["minimum"])))
    out["figure"] = {"omega": [round(float(x), 5) for x in om[sel]], "ratio_db": [round(float(x), 3) for x in db],
                     "minimum": tdse["0.95"]["minimum"], "minimum_db": round(float(db[i_min]), 3),
                     "velocity_sfa": pred["velocity"]["omega_sfa"], "length_sfa": pred["length"]["omega_sfa"],
                     "velocity_k_sqrt2w": pred["velocity"]["omega_k_sqrt2w"], "cutoff": float(cutoff), "gate": 0.95}
    return out


# ------------------------------------------------------------------------------------- irecs
def _irecs_expv_reference(self, phi, coef, m_max=40, tol=1e-12):
    """A private Arnoldi step of the irECS atom, the reference of the shared step (scipy's exponential of the Hessenberg
    matrix)."""
    from scipy.linalg import expm
    v0 = phi.ravel()
    beta = np.linalg.norm(v0)
    if beta == 0.0 or coef == 0.0:
        return phi.copy()
    shape = phi.shape
    Vb = np.zeros((m_max + 1, v0.size), complex)
    Hh = np.zeros((m_max + 1, m_max), complex)
    Vb[0] = v0 / beta
    for j in range(m_max):
        w = (coef * self._p_matvec(Vb[j].reshape(shape))).ravel()
        for i in range(j + 1):
            Hh[i, j] = np.vdot(Vb[i], w)
            w = w - Hh[i, j] * Vb[i]
        Hh[j + 1, j] = np.linalg.norm(w)
        Em = expm(Hh[: j + 1, : j + 1])
        err = abs(Hh[j + 1, j]) * abs(Em[j, 0]) * beta
        if err < tol * beta or abs(Hh[j + 1, j]) < 1e-300:
            return (beta * (Em[:, 0] @ Vb[: j + 1])).reshape(shape)
        Vb[j + 1] = w / Hh[j + 1, j]
    half = _irecs_expv_reference(self, phi, 0.5 * coef, m_max, tol)          # not converged: two half steps
    return _irecs_expv_reference(self, half, 0.5 * coef, m_max, tol)


def _irecs_matrices(seed: int, n: int = 60) -> tuple:
    """Random complex matrices of four kinds (spectral radius about 1) and a start vector: non-normal, complex
    skew-symmetric, upper triangular with a real diagonal, dissipative (exp(-i s A) a contraction for s >= 0)."""
    rng = np.random.default_rng(seed)

    def gauss():
        return (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2 * n)
    G, B = gauss(), gauss()
    T = np.triu(np.sqrt(2.0) * gauss(), 1) + np.diag(rng.uniform(-1, 1, n))
    X, C = gauss(), gauss()
    D = 0.5 * (X + X.conj().T) - 0.3j * (C @ C.conj().T)
    v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return {"non-normal": G, "skew-symmetric": B - B.T, "triangular": T, "dissipative": D}, v


def _irecs_route(atom, step) -> dict:
    """Route the atom's Arnoldi step through ``step`` (phi, coef, m_max, tol) and record the Krylov dimension (products
    of p_z) of every step; the wrappers return what they are given, so the numerics are untouched."""
    pm = atom._p_matvec
    rec = {"products": 0, "dims": []}

    def products(x):
        rec["products"] += 1
        return pm(x)

    def expv(phi, coef, m_max=40, tol=1e-12):
        n0 = rec["products"]
        out = step(phi, coef, m_max, tol)
        rec["dims"].append(rec["products"] - n0)
        return out
    atom._p_matvec, atom._expv = products, expv
    return rec


def _irecs_production(label: str, make_atom, run) -> dict:
    """A production run with the shared step (ECSVelocityAtom._expv on arnoldi_expm) and with the private step:
    every output array bit for bit, with the steps and Krylov dimensions."""
    import types
    res, recs = {}, {}
    for route in ("shared", "private"):
        atom = make_atom()
        fn = type(atom)._expv if route == "shared" else _irecs_expv_reference
        recs[route] = _irecs_route(atom, types.MethodType(fn, atom))
        c0 = time.process_time()
        res[route] = run(atom)
        print(f"  {label}, {route} step: {time.process_time() - c0:.0f} s", flush=True)
    a, b = res["shared"], res["private"]
    same, diff, numbers = True, 0.0, 0
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        ok = bool(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes())
        same = same and ok
        numbers += int(x.size)
        if not ok:
            diff = max(diff, float(np.nanmax(np.abs(x - y))))
    dims = np.array(recs["shared"]["dims"])
    same = same and recs["shared"]["dims"] == recs["private"]["dims"]
    print(f"{label}: {numbers} numbers bit for bit: {same}; {dims.size} Arnoldi steps of dimension {dims.min()}-{dims.max()}",
          flush=True)
    return {"label": label, "outputs": sorted(a), "numbers_compared": numbers, "bit_for_bit": same, "largest_difference": diff,
            "arnoldi_steps": int(dims.size), "products": int(dims.sum()), "dim_min": int(dims.min()), "dim_max": int(dims.max()),
            "dim_mean": float(dims.mean()), "split_steps": int(np.sum(dims > 40))}


def part_irecs() -> dict:
    """The shared Arnoldi step at production settings: arnoldi_expm against the dense exponential and its estimate against the true error
    over twelve seeds of four kinds of random matrices and on the irECS p_z; the production irECS runs of
    docs/tdse3d_methods.py (the 400-bohr box and irECS at theta = 0.3 and 0.5) and the iSURF run of docs/engine_numbers_sfa.py
    with the shared step against the private step."""
    from scipy.linalg import expm

    from ultrafastq.numerics.propagators import arnoldi_expm
    from ultrafastq.tdse3d.fedvr import graded_elements
    from ultrafastq.tdse3d.flux import irecs_surface_run, isurf_spectrum
    from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    from ultrafastq.tdse3d.potentials import Coulomb, TruncatedPotential
    from ultrafastq.tdse3d.pulses import LibraryPulse, VectorPotentialPulse
    out: dict = {}
    kinds = ("non-normal", "skew-symmetric", "triangular", "dissipative")
    dense = {k: [] for k in kinds}
    single = {k: [] for k in kinds}
    split = {k: [] for k in kinds}
    single_splits = 0
    for seed in range(12):
        M, v = _irecs_matrices(seed)
        for name, A in M.items():
            for tau in (0.3, 1.0, 3.0, 6.0, 1.0 - 0.5j):
                ref = expm(-1j * tau * A) @ v
                w, _, _ = arnoldi_expm(lambda x, A=A: A @ x, v, tau)
                dense[name].append(float(np.linalg.norm(w - ref) / np.linalg.norm(ref)))
                if isinstance(tau, complex):
                    continue
                for tol in (1e-3, 1e-5, 1e-7, 1e-9):
                    w, est, nmv = arnoldi_expm(lambda x, A=A: A @ x, v, tau, tol=tol)
                    single[name].append(float(np.linalg.norm(w - ref) / est))
                    single_splits += int(nmv > 40)
                    w, est, nmv = arnoldi_expm(lambda x, A=A: A @ x, v, tau, tol=tol, m_max=8)
                    split[name].append(float(np.linalg.norm(w - ref) / est))
    allsingle = [x for k in kinds for x in single[k]]
    out["random"] = {"n": 60, "seeds": 12, "taus": [0.3, 1.0, 3.0, 6.0, "1 - 0.5i"], "tolerances": [1e-3, 1e-5, 1e-7, 1e-9],
                     "dense_worst": max(max(v) for v in dense.values()), "dense_by_kind": {k: max(v) for k, v in dense.items()},
                     "single": {"max_ratio": max(allsingle), "median_ratio": float(np.median(allsingle)), "min_ratio": min(allsingle),
                                "cases": len(allsingle), "split_within_m_max_40": single_splits,
                                "max_ratio_by_kind": {k: max(v) for k, v in single.items()}},
                     "split_m_max_8": {k: {"max_ratio": max(v), "cases": len(v), "above_one": int(sum(x > 1 for x in v))}
                                       for k, v in split.items()}}
    print(f"random matrices: dense worst {out['random']['dense_worst']:.1e}; single steps error/estimate max "
          f"{max(allsingle):.3f}, median {np.median(allsingle):.3f} ({len(allsingle)} cases); split steps "
          + ", ".join(f"{k} {max(v):.2f}" for k, v in split.items()), flush=True)
    b = list(np.round(np.arange(0, 2.0001, 0.25), 10)) + list(np.arange(3.0, 28.0001, 1.0))
    atom = ECSVelocityAtom(TruncatedPotential(Coulomb(1.0), r_cut=14.0, width=4.0),
                           basis=ECSRadialBasis(np.array(b), 8, R0=22.0, theta=0.3, n_inf=20, alpha=0.6), l_max=2, m=0, l_init=0, n_bound=1)
    shape = (len(atom.l_values), atom.basis.n)
    P = np.array([atom._p_matvec(e.reshape(shape)).ravel() for e in np.eye(shape[0] * shape[1], dtype=complex)]).T
    rng = np.random.default_rng(5)
    psi = np.zeros(shape, complex)
    psi[0] = atom.phi_init
    rnd = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    d_ir, r_ir, dims = [], [], []
    for Af in (0.5, 3.0, 25.0):
        U = expm(-0.04j * Af * P)
        for s in (psi, rnd, psi + 1e-3 * rnd):
            ref = (U @ s.ravel()).reshape(shape)
            w, _, nmv = arnoldi_expm(atom._p_matvec, s, 0.04 * Af)
            d_ir.append(float(np.linalg.norm(w - ref) / np.linalg.norm(ref)))
            dims.append(nmv)
            for tol in (1e-3, 1e-5, 1e-7, 1e-9):
                w, est, _ = arnoldi_expm(atom._p_matvec, s, 0.04 * Af, tol=tol)
                r_ir.append(float(np.linalg.norm(w - ref) / est))
    out["irecs_operator"] = {"unknowns": int(P.shape[0]), "skew_symmetry": float(np.max(np.abs(P + P.T))),
                             "norm_2": float(np.linalg.norm(P, 2)), "taus": [0.02, 0.12, 1.0], "dense_worst": max(d_ir),
                             "max_ratio": max(r_ir), "median_ratio": float(np.median(r_ir)), "cases": len(r_ir),
                             "products_max": int(max(dims))}
    print(f"irECS p_z ({P.shape[0]} unknowns): dense worst {max(d_ir):.1e}; error/estimate max {max(r_ir):.3f}", flush=True)
    R0, lmax = 25.0, 10
    inner = graded_elements(R0, inner=2.0, h_inner=0.5, h_outer=2.5)
    big = np.concatenate([inner, R0 + 2.5 * np.arange(1, int(375 / 2.5) + 1)])
    pulse = LibraryPulse(0.05, 0.114, 2)

    def b1run(at):
        r = at.run(pulse, dt=0.05, pts_per_cycle=50, post_time=40.0)
        o = {k: r[k] for k in ("t", "dipole", "acceleration", "norm_inner", "phi")}
        o.update({f"populations_l{l}": np.array(r["populations"][l]) for l in sorted(r["populations"])})
        return o
    prod = [_irecs_production("docs/tdse3d_methods.py: the 400-bohr box (theta = 0)",
                              lambda: ECSVelocityAtom(basis=ECSRadialBasis(big, order=8, R0=R0), l_max=lmax, n_bound=3), b1run)]
    for theta, n_inf in ((0.3, 20), (0.5, 30)):
        prod.append(_irecs_production(f"docs/tdse3d_methods.py: irECS at theta = {theta}",
                                      lambda theta=theta, n_inf=n_inf: ECSVelocityAtom(
                                          basis=ECSRadialBasis(inner, order=8, R0=R0, theta=theta, n_inf=n_inf, alpha=0.5),
                                          l_max=lmax, n_bound=3), b1run))
    pot = TruncatedPotential(Coulomb(1.0), r_cut=20.0, width=5.0)
    bb = list(np.round(np.arange(0, 2.0001, 0.25), 10)) + list(np.arange(3.0, 40.0001, 1.0))
    xuv = VectorPotentialPulse(E0=0.003, omega=1.0, n_cycles=10)
    E = np.linspace(0.25, 0.75, 51)

    def isurf(at):
        s = irecs_surface_run(at, xuv, 24.0, dt=0.02, pts_per_cycle=40)
        iso = isurf_spectrum(at, s, E)
        return {"phi": s["phi"], "t": s["record"]["t"], "surface_phi": s["record"]["phi"], "surface_dphi": s["record"]["dphi"],
                "A": s["record"]["A"], "dPdE": iso["dPdE"], "amplitude": iso["amplitude"]}
    prod.append(_irecs_production("docs/engine_numbers_sfa.py: iSURF at 27 eV", lambda: ECSVelocityAtom(
        pot, basis=ECSRadialBasis(np.array(bb), 10, R0=30.0, theta=0.3, n_inf=24, alpha=0.6), l_max=3, m=0, l_init=0, n_bound=2), isurf))
    out["production"] = prod
    out["production_all_bit_for_bit"] = bool(all(p["bit_for_bit"] for p in prod))
    out["figure"] = {}
    return out


# ---------------------------------------------------------------------------------- source3d
def _source3d_rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _source3d_backward(p) -> float:
    """The forward kernel against the Gram matrix of d psi(t_j) back-propagated to t = 0 with S^-1 = conj S conj (no
    absorber; hydrogen l_max 6, source times every 5 of 40 samples): the largest deviation over the largest |K|."""
    from ultrafastq.sources.atomic3d import StackPropagator, dipole_kernel_3d
    from ultrafastq.tdse3d.solver import TDSE3D
    s = TDSE3D(l_max=6, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=2, l_bound=1)
    t = s.run(p, dt=0.05, pts_per_cycle=40, stop_after=1)["t"]
    kd = dipole_kernel_3d(s, p, t, stride=5, dt=0.05)
    n_sub, h = kd["n_sub"], kd["dt"]
    prop = StackPropagator(s, h)
    keep = np.arange(0, t.size, 5)
    psi = np.zeros((1, len(s.l_values), s.grid.n), complex)
    psi[0, 0] = s.phi_init
    dpsi, mean = [], []
    for k in range(keep[-1] + 1):
        if k in keep:
            dpsi.append(prop.apply_cos(psi[0], prop.r))
            mean.append(prop.expect_cos(psi, prop.r)[0])
        if k < keep[-1]:
            for j in range(n_sub):
                prop.step(psi, float(p.field(np.array([t[k] + (j + 0.5) * h]))[0]))
    R = keep.size
    back = np.zeros((R, len(s.l_values), s.grid.n), complex)
    n_in = 0
    for k in range(keep[-1], -1, -1):
        if k in keep:
            back[n_in] = np.conj(dpsi[int(np.searchsorted(keep, k))])
            n_in += 1
        if k > 0:
            for j in range(n_sub - 1, -1, -1):
                prop.step(back[:n_in], float(p.field(np.array([t[k - 1] + (j + 0.5) * h]))[0]))
    X = np.conj(back[::-1]).reshape(R, -1)
    gram = (np.conj(X) @ X.T) * s.grid.dr - np.outer(mean, mean)
    return float(np.max(np.abs(kd["kernel"] - gram)) / np.max(np.abs(gram)))


def part_source3d() -> dict:
    from ultrafastq.correlations import cumulants_from_kernel
    from ultrafastq.modes import harmonic_spec
    from ultrafastq.numerics import quadrature
    from ultrafastq.sources.atomic3d import (
        dipole_kernel_3d,
        field_free_photon_numbers,
        kernel_budget_3d,
        mode_moments_3d,
        run_stack,
        sum_over_states_kernel,
    )
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR
    from ultrafastq.tdse3d.pulses import LibraryPulse
    from ultrafastq.tdse3d.solver import TDSE3D
    out: dict = {}
    t0 = time.time()
    # the identities, at the settings of the record's checks (cell atomic-kernel-3d and the SM text)
    p = LibraryPulse(0.1, 0.114, 1)
    s = TDSE3D(l_max=8, dr=0.2, r_abs=20.0, width=15.0, n_bound=3, l_bound=2)
    run = s.run(p, dt=0.05, pts_per_cycle=40)
    kd = dipole_kernel_3d(s, p, run["t"], stride=3, dt=0.05)
    ka = dipole_kernel_3d(s, p, run["t"], stride=13, dt=0.05, operator="acceleration")
    psi = np.zeros((len(s.l_values), s.grid.n), complex)
    psi[0] = s.phi_init
    one = run_stack(s, psi, p, run["t"], dt=0.05)
    names = ("dipole", "acceleration", "norm", "phi")
    ev = [np.linalg.eigvalsh(k["kernel"]) for k in (kd, ka)]
    out["identity"] = {
        "stack_max": max(_source3d_rel(one[k][0], run[k]) for k in names),
        "stack_bit": all(bool(np.array_equal(one[k][0], run[k])) for k in names),
        "mean_max": max(_source3d_rel(kd["mean_full"], run["dipole"]), _source3d_rel(ka["mean_full"], run["acceleration"])),
        "mean_bit": bool(np.array_equal(kd["mean_full"], run["dipole"]) and np.array_equal(ka["mean_full"], run["acceleration"])),
        "absorbed": 1.0 - float(run["norm"][-1]), "psd_dipole": float(ev[0].min() / ev[0].max()),
        "psd_acceleration": float(ev[1].min() / ev[1].max()), "steps": int(kd["n_sub"] * run["t"].size),
        "n_sources": [int(kd["n_sources"]), int(ka["n_sources"])], "state_steps": [int(kd["state_steps"]), int(ka["state_steps"])],
        "single_runs": [float(kd["single_runs"]), float(ka["single_runs"])],
        "setup": "hydrogen, TDSE3D l_max 8, dr 0.2, absorber from 20 a.u. (it removes "
                 f"{100 * (1.0 - float(run['norm'][-1])):.1f} % of the norm); 400 nm, one cycle, E0 = 0.1 a.u. (3.5e14 W/cm^2), "
                 "40 samples per cycle, steps of 0.049 a.u.; kernels with 14 (dipole) and 4 (acceleration) source times"}
    print(f"identities: stack {out['identity']['stack_max']:.1e}, mean {out['identity']['mean_max']:.1e}, psd "
          f"{out['identity']['psd_dipole']:.1e}; {time.time() - t0:.0f} s", flush=True)
    # the field-free kernel against the sum over states
    t = np.linspace(0.0, 20.0, 101)
    g1 = TDSE3D(l_max=2, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=2, l_bound=1)
    g2 = TDSE3D(l_max=3, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_init=2, l_init=1, n_bound=2, l_bound=1)
    g3 = TDSE3DFEDVR(l_max=2, order=8, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=2, l_bound=1)
    cases = []
    for name, g, op in (("1s dipole", g1, "dipole"), ("1s acceleration", g1, "acceleration"), ("2p dipole", g2, "dipole"),
                        ("1s dipole FE-DVR", g3, "dipole")):
        k0 = dipole_kernel_3d(g, np.zeros_like(t), t, stride=5, dt=0.05, operator=op,
                              psi0=sum_over_states_kernel(g, t[:2], operator=op)["psi0"])
        ref = sum_over_states_kernel(g, k0["t"], h=k0["dt"], operator=op)
        n, h, E = k0["n_sub"] * (t.size - 1), k0["dt"], ref["spectral_radius"]
        bound = float(10 * np.finfo(float).eps * (n * (1 + h * E / 4) + 20.0 * E))
        cases.append({"case": name, "deviation": float(np.max(np.abs(k0["kernel"] - ref["kernel"])) / ref["sum_rule"]),
                      "bound": bound, "sum_rule": float(ref["sum_rule"]), "spectral_radius": float(E),
                      "exact_frequencies": float(np.max(np.abs(k0["kernel"] - sum_over_states_kernel(g, k0["t"], operator=op)["kernel"]))
                                                 / ref["sum_rule"])})
    out["field_free"] = cases
    out["backward"] = _source3d_backward(p)
    print("field-free: " + ", ".join(f"{c['case']} {c['deviation']:.1e}/{c['bound']:.1e}" for c in cases)
          + f"; backward route {out['backward']:.1e}; {time.time() - t0:.0f} s", flush=True)
    # the accumulator route against the kernel route on the same source times
    modes = harmonic_spec(0.114, [3, 5])
    rows = []
    for k, op, env_full in ((kd, "dipole", np.sin(np.pi * run["t"] / p.tau) ** 2), (ka, "acceleration", np.ones(run["t"].size))):
        e = env_full[::k["stride"]]
        ref = cumulants_from_kernel(e * k["mean"], k["kernel"] * np.outer(e, e), k["t"], modes, 1.0).moments()
        acc = mode_moments_3d(s, p, run["t"], orders=[3, 5], omega=0.114, stride=k["stride"], dt=0.05, operator=op, envelope=env_full)
        P = np.exp(1j * np.outer([3 * 0.114, 5 * 0.114], k["t"])) * (quadrature.weights(k["t"]) * e)[None, :]
        X = np.sum(np.abs(P), axis=1) ** 2 * max(np.max(np.real(np.diag(k["kernel"]))), np.max(k["mean"] ** 2))
        XX = np.sqrt(np.outer(X, X))
        rows.append({"operator": op, "n_sources": int(k["n_sources"]), "single_runs": float(acc["single_runs"]),
                     "deviation": max(float(np.max(np.abs(acc["normal"] - ref.normal) / XX)), float(np.max(np.abs(acc["pair"] - ref.pair) / XX)),
                                      float(np.max(np.abs(acc["alpha"] - ref.alpha) / np.sqrt(X)))),
                     "N": [float(x) for x in np.real(np.diag(ref.normal))], "abs_M": [float(x) for x in np.abs(np.diag(ref.pair))]})
    out["accumulator"] = {"rows": rows, "deviation": max(r["deviation"] for r in rows)}
    print(f"accumulator against kernel: {out['accumulator']['deviation']:.1e}; {time.time() - t0:.0f} s", flush=True)
    # the aliasing floor on the production grid, and the accumulator route at every step
    w = _w(800)
    T = 2 * np.pi / w
    h = T / 2400
    orders = list(range(3, 22, 2))
    gp = TDSE3D(l_max=1, dr=0.1, r_abs=100.0, width=100.0, imag_ampl=0.0, n_bound=1, l_bound=0)
    psi0 = sum_over_states_kernel(gp, [0.0, h])["psi0"]
    sr = float(sum_over_states_kernel(gp, [0.0])["sum_rule"])
    al: dict = {"h": float(h), "orders": orders, "grid": "hydrogen, TDSE3D dr 0.1, r_max 200, l = 0 and 1, no absorber",
                "sum_rule": sr}
    for nc in (2, 8):
        tau = nc * T
        lim = field_free_photon_numbers(gp, orders=orders, omega=w, tau=tau, h=h)["N"]
        sp, fmax, fall = [], [], []
        for npc in (25, 50, 100, 200, 400, 800):
            tt = np.linspace(0.0, tau, nc * npc + 1)
            fl = field_free_photon_numbers(gp, tt, orders=orders, omega=w, h=h, envelope=np.sin(np.pi * tt / tau) ** 2)["N"]
            sp.append(float(tt[1] - tt[0]))
            fmax.append(float(np.max(fl)))
            fall.append([float(x) for x in fl])
        tt = np.linspace(0.0, tau, nc * 2400 + 1)
        env = np.sin(np.pi * tt / tau) ** 2
        acc = mode_moments_3d(gp, np.zeros_like(tt), tt, orders=orders, omega=w, dt=0.05, envelope=env, psi0=psi0)
        Na = np.real(np.diag(acc["normal"]))
        Xs = np.sum(np.abs(np.exp(1j * np.outer(np.array(orders) * w, tt)) * (quadrature.weights(tt) * env)[None, :]), axis=1) ** 2 * sr
        al[f"cycles_{nc}"] = {"spacing": sp, "floor_max": fmax, "floor": fall, "limit": [float(x) for x in lim],
                              "limit_max": float(np.max(lim)), "limit_min": float(np.min(lim)),
                              "accumulator": [float(x) for x in Na], "accumulator_max": float(np.max(Na)),
                              "accumulator_rel": float(np.max(np.abs(Na / lim - 1))),
                              "accumulator_abs": float(np.max(np.abs(Na - lim))),
                              "accumulator_over_scale": float(np.max(np.abs(Na - lim) / Xs)),
                              "accumulator_n_sub": int(acc["n_sub"]), "accumulator_states": int(acc["n_states"]),
                              "accumulator_single_runs": float(acc["single_runs"])}
        print(f"{nc} cycles: floor {fmax[1]:.2e} at 2.2 a.u., {fmax[3]:.2e} at 0.55 a.u., limit {np.max(lim):.2e}; accumulator "
              f"{al[f'cycles_{nc}']['accumulator_rel']:.1e} relative, {al[f'cycles_{nc}']['accumulator_abs']:.1e} absolute; "
              f"{time.time() - t0:.0f} s", flush=True)
    rf: dict = {}
    gr = TDSE3D(l_max=1, dr=0.2, r_abs=50.0, width=50.0, imag_ampl=0.0, n_bound=1, l_bound=0)
    rf["limit"] = [float(x) for x in field_free_photon_numbers(gr, orders=orders, omega=w, tau=2 * T, h=h)["N"]]
    for npc in (50, 200):
        tt = np.linspace(0.0, 2 * T, 2 * npc + 1)
        rf[str(npc)] = [float(x) for x in field_free_photon_numbers(gr, tt, orders=orders, omega=w, h=h,
                                                                    envelope=np.sin(np.pi * tt / (2 * T)) ** 2)["N"]]
    al["reduced"] = rf
    out["aliasing"] = al
    # costs of a production run (hydrogen, l_max 60, dr 0.1, r_max 200, 800 nm, steps of T/2400): operation counts only
    n_l, n_r = 61, 2000
    cost = {}
    for nc in (2, 8):
        kb = kernel_budget_3d(n_l, n_r, 200 * nc, 12, 1)                  # source times every 0.55 a.u.
        steps = 2400 * nc
        cost[f"cycles_{nc}"] = {"kernel_sources": int(kb["n_sources"]), "kernel_single_runs": float(kb["single_runs"]),
                                "kernel_point_steps": float(kb["point_steps"]), "kernel_memory_gb": float(kb["memory_bytes"] / 1e9),
                                "accumulator_single_runs": float(1 + len(orders)),
                                "accumulator_point_steps": float((1 + len(orders)) * steps * n_l * n_r),
                                "accumulator_memory_gb": float(16 * (1 + len(orders)) * n_l * n_r / 1e9)}
    out["cost"] = {"n_l": n_l, "n_r": n_r, "modes": len(orders), "rows": cost}
    two, eight = al["cycles_2"], al["cycles_8"]
    out["figure"] = {"spacing": two["spacing"], "floor_2": two["floor_max"], "floor_8": eight["floor_max"],
                     "limit_2": two["limit_max"], "limit_8": eight["limit_max"], "h": al["h"],
                     "accumulator_2": two["accumulator_max"], "accumulator_8": eight["accumulator_max"]}
    print(f"done; {time.time() - t0:.0f} s", flush=True)
    return out


# ------------------------------------------------------------------------------------ manybody
def _manybody_peak(w_ev, s) -> dict:
    """The maximum of a curve sampled on a uniform grid (the parabola through the largest sample and its neighbours) and
    its full width at half maximum (the half-maximum crossings nearest to the maximum, interpolated linearly; None when a
    crossing lies outside the window)."""
    w, s = np.asarray(w_ev, float), np.asarray(s, float)
    i = int(np.argmax(s))
    peak, height = float(w[i]), float(s[i])
    if 0 < i < s.size - 1:
        den = s[i - 1] - 2 * s[i] + s[i + 1]
        x = 0.5 * (s[i - 1] - s[i + 1]) / den if den != 0 else 0.0
        peak, height = float(w[i] + x * (w[1] - w[0])), float(s[i] - 0.25 * (s[i - 1] - s[i + 1]) * x)
    half = 0.5 * height
    j = i
    while j > 0 and s[j - 1] >= half:
        j -= 1
    k = i
    while k < s.size - 1 and s[k + 1] >= half:
        k += 1
    lo = None if j == 0 else float(w[j - 1] + (half - s[j - 1]) / (s[j] - s[j - 1]) * (w[j] - w[j - 1]))
    hi = None if k == s.size - 1 else float(w[k] + (s[k] - half) / (s[k] - s[k + 1]) * (w[k + 1] - w[k]))
    return {"peak_ev": peak, "height_mb": height, "lo_ev": lo, "hi_ev": hi,
            "fwhm_ev": None if lo is None or hi is None else hi - lo}


def _manybody_g2(m: dict) -> bool:
    """Gate G2's criterion for one model: the maximum within 15 eV of 100 eV and the FWHM within 15 eV of 40 eV."""
    return bool(m["fwhm_ev"] is not None and abs(m["peak_ev"] - 100.0) <= 15.0 and abs(m["fwhm_ev"] - 40.0) <= 15.0)


def _manybody_first_order(TP, p, E, Ip):
    """First-order photoelectron spectrum dP/dE = sigma |E(omega)|^2 / (4 pi^2 alpha omega), omega = E + I_p."""
    from ultrafastq.tdse3d.continuum import FINE_STRUCTURE, photoionization_cross_section
    om = np.asarray(E) + Ip
    sig = photoionization_cross_section(TP, 1, 0, om)["sigma"]
    tt = np.linspace(0.0, p.tau, 20001)
    Ew = np.array([np.trapezoid(p.field(tt) * np.exp(1j * x * tt), tt) for x in om])
    return sig * np.abs(Ew) ** 2 / (4 * np.pi**2 * FINE_STRUCTURE * om)


def _manybody_hf() -> tuple:
    """He, Ne, Ar, Kr and Xe on the default grids against the Hartree-Fock limit of Saito (2009)."""
    from ultrafastq.manybody.hartree_fock import HF_REFERENCE, hartree_fock
    rows, xe = {}, None
    for sym in ("He", "Ne", "Ar", "Kr", "Xe"):
        a = hartree_fock(sym)
        ref = HF_REFERENCE[sym]
        rows[sym] = {"E": float(a.total_energy), "E_limit": float(ref["E"]), "dE": float(a.total_energy - ref["E"]),
                     "eps": {f"{n}{'spdf'[l]}": float(a.energies[(n, l)]) for (n, l) in ref["eps"]},
                     "eps_dev": max(abs(float(a.energies[k] - v)) for k, v in ref["eps"].items()),
                     "virial": float(a.virial_ratio - 2.0), "n_points": int(a.grid.n),
                     "iterations": int(a.info["iterations"])}
        if sym == "Xe":
            xe = a
    return rows, xe


def _manybody_c1() -> dict:
    """Cell sae-polarization-zero at the setting of the record's check, and the polarization terms switched on (alpha_c
    and r_c are test inputs, not the polarizability of Ar+): the first-order level shift and unitarity."""
    from ultrafastq.manybody.core_polarization import CorePolarizationPotential, PolarizedCoreSAE
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, FEDVRGrid, fedvr_bound_states
    from ultrafastq.tdse3d.potentials import TongLin
    from ultrafastq.tdse3d.pulses import LibraryPulse
    kw = dict(l_max=3, bounds=np.arange(0, 30.0 + 1e-9, 2.0), order=10, r_abs=20.0, width=10.0, imag_ampl=10.0)
    p = LibraryPulse(0.05, 0.3, 2.0)
    a = TDSE3DFEDVR(TongLin("Ar"), **kw).run(p, dt=0.1, pts_per_cycle=16)
    b = PolarizedCoreSAE(TongLin("Ar"), alpha_c=0.0, r_c=1.0, **kw).run(p, dt=0.1, pts_per_cycle=16)
    names = ("dipole", "acceleration", "norm", "phi")
    dev = max(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))) for k in names)
    bit = all(bool(np.array_equal(a[k], b[k])) for k in names)
    g = FEDVRGrid(np.arange(0, 40.0 + 1e-9, 1.0), 10)
    V = TongLin("Ar")
    E0, v0 = fedvr_bound_states(g, V, 1, k=1, sigma=-0.6)
    rc = 1.5
    first = float(np.sum(v0[0] ** 2 * (-0.5 / (g.r**2 + rc**2) ** 2)))
    rem = []
    for al in (0.2, 0.1):
        Ea, _ = fedvr_bound_states(g, CorePolarizationPotential(V, al, rc), 1, k=1, sigma=-0.6)
        rem.append(float(Ea[0] - E0[0] - al * first))
    s = PolarizedCoreSAE(V, alpha_c=2.0, r_c=rc, l_max=3, bounds=np.arange(0, 30.0 + 1e-9, 2.0), order=10, r_abs=30.0,
                         width=1.0)
    o = s.run(LibraryPulse(0.08, 0.3, 1.0), dt=0.1, pts_per_cycle=16)
    return {"max_abs": dev, "bitwise": bit, "samples": int(np.asarray(a["dipole"]).size),
            "dipole_max": float(np.max(np.abs(np.asarray(a["dipole"])))), "shift_per_alpha": first, "remainder": rem,
            "remainder_ratio": rem[0] / rem[1], "norm_dev": float(np.max(np.abs(np.asarray(o["norm"]) - 1))),
            "setup": "argon (Tong-Lin), l_max 3, FE-DVR to r = 30 a.u. (order 10), absorber from 20 a.u.; E0 = 0.05 a.u., "
                     "omega = 0.3 a.u., two cycles, 16 samples per cycle; alpha_c = 0"}


def _manybody_c2() -> dict:
    """Cell tdcis-single-orbital: the one-electron identity, the Crank-Nicolson order, the cross-section against the
    continuum states (with the CAP flux) and the channel tSURFF against the SAE tSURFF (the settings of the record and
    the tests)."""
    from ultrafastq.manybody.hartree_fock import CentralPotentialReference
    from ultrafastq.manybody.tdcis import TDCIS, SAEEigenbasis, channel_spectra
    from ultrafastq.tdse3d.continuum import photoionization_cross_section
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, FEDVRGrid
    from ultrafastq.tdse3d.potentials import Coulomb, TruncatedPotential
    from ultrafastq.tdse3d.pulses import LibraryPulse
    from ultrafastq.tdse3d.tsurff import tsurff_spectrum
    bounds = np.arange(0, 30.0 + 1e-9, 2.0)
    g = FEDVRGrid(bounds, 10)
    p = LibraryPulse(0.05, 0.5, 2.0)
    n_t = 40
    sample = p.tau / n_t
    n_sub = int(np.ceil(sample / 0.32 - 1e-9))
    ts = np.arange(n_t * n_sub + 1) * (sample / n_sub)
    e = TDCIS(CentralPotentialReference(Coulomb(1.0), g), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital",
              coupling="none", l_max=3, e_cut=30.0)
    dc = e.run(p, ts, observe_every=n_sub)["dipole"][:n_t]
    ds = SAEEigenbasis(Coulomb(1.0), g, l_max=3, e_cut=30.0).run(p, ts, observe_every=n_sub)["dipole"][:n_t]
    errs, hs = [], []
    for dt in (0.1, 0.05):
        r = TDSE3DFEDVR(Coulomb(1.0), l_max=3, bounds=bounds, order=10, r_abs=30.0, width=1.0).run(p, dt=dt,
                                                                                                   pts_per_cycle=n_t // 2)
        errs.append(float(np.max(np.abs(np.asarray(r["dipole"]) - dc))))
        hs.append(float(r["dt"]))
    out = {"identity": float(np.max(np.abs(dc - ds))), "dipole_max": float(np.max(np.abs(ds))),
           "cfm4_step": float(sample / n_sub), "cn_errors": errs, "cn_steps": hs,
           "cn_ratio": errs[0] / errs[1], "cn_expected": (hs[0] / hs[1]) ** 2,
           "cn_order_dev": abs(errs[0] / errs[1] / (hs[0] / hs[1]) ** 2 - 1),
           "setup": "hydrogen, l_max 3, FE-DVR to r = 30 a.u. (order 10), the eigenbasis below 30 hartree; E0 = 0.05 a.u., "
                    "omega = 0.5 a.u., two cycles, 40 samples, CFM4 in both"}
    w = np.array([0.8, 1.0, 1.5, 2.0])
    k6 = photoionization_cross_section(Coulomb(1.0), 1, 0, w)["sigma"]
    eh = TDCIS(CentralPotentialReference(Coulomb(1.0), FEDVRGrid(np.arange(0, 150.0 + 1e-9, 2.0), 10)),
               hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=1, parity=-1, e_cut=10.0,
               cap=(80.0, 3e-4, 2))
    Hm = eh.hamiltonian_matrix()
    ps = eh.partial_cross_sections(w, H=Hm, method="solve")
    out.update({"sigma_length": float(np.max(np.abs(eh.cross_section(w, H=Hm)["sigma"] / k6 - 1))),
                "sigma_velocity": float(np.max(np.abs(eh.cross_section(w, form="velocity", H=Hm)["sigma"] / k6 - 1))),
                "sigma_flux": float(np.max(np.abs(ps["sigma_total"] - ps["sigma_resonant"])) / np.max(k6)),
                "sigma_omegas": [float(x) for x in w]})
    TP = TruncatedPotential(Coulomb(1.0), 12.0, 4.0)
    bt = np.arange(0, 50.0 + 1e-9, 2.0)
    pt = LibraryPulse(0.005, 2.0, 3.0)
    E = np.linspace(1.2, 1.8, 7)
    s = TDSE3DFEDVR(TP, l_max=2, bounds=bt, order=10, r_abs=25.0, width=25.0, imag_ampl=2.0)
    ref = tsurff_spectrum(s.run(pt, dt=0.05, pts_per_cycle=20, surface=15.0, post_time=15.0)["surface_record"], E,
                          n_theta=12)["dPdE"]
    et = TDCIS(CentralPotentialReference(TP, FEDVRGrid(bt, 10)), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital",
               coupling="none", l_max=2, e_cut=12.0, cap=(25.0, 4e-3, 2))
    T = pt.tau + 15.0
    run = et.run(pt, np.linspace(0.0, T, int(round(T / 0.2)) + 1), surface=15.0, observe_every=1000)
    dP = list(channel_spectra(run["surface"], E, n_theta=12, refine=4)["channels"].values())[0]["dPdE"]
    out["tsurff_vs_sae"] = float(np.max(np.abs(dP / ref - 1)))
    return out


def _manybody_so() -> dict:
    """Neon: the spin-orbital form with zero splitting against the singlet form (the setting of the record's check)."""
    from ultrafastq.manybody.hartree_fock import atomic_grid, hartree_fock
    from ultrafastq.manybody.tdcis import TDCIS
    from ultrafastq.tdse3d.pulses import LibraryPulse
    neon = hartree_fock("Ne", grid=atomic_grid(10, 20.0, order=8, growth=1.5, h_max=2.0))
    p = LibraryPulse(0.1, 1.0, 1.0)
    t = np.linspace(0, p.tau, 31)
    kw = dict(l_max=2, coupling="full", e_cut=10.0)
    o1 = TDCIS(neon, [(2, 0), (2, 1)], mirror=True, **kw).run(p, t)
    o2 = TDCIS(neon, [(2, 0), (2, 1)], spin="spin_orbital", **kw).run(p, t)
    return {"dipole": float(np.max(np.abs(o1["dipole"] - o2["dipole"]))),
            "populations": abs(float(o1["hole_populations"][-1].sum() - o2["hole_populations"][-1].sum())),
            "norm": max(float(np.max(np.abs(o["norm"] - 1))) for o in (o1, o2)),
            "dipole_max": float(np.max(np.abs(o1["dipole"])))}


def _manybody_tsurff() -> dict:
    """First-order photoionization from the channel tSURFF of the one-electron TDCIS (the record's setting, and 30 a.u.
    after the pulse instead of 90) and from the SAE tSURFF of TDSE3DFEDVR (surface at 25 a.u., 90 a.u. after the pulse)."""
    from ultrafastq.manybody.hartree_fock import CentralPotentialReference
    from ultrafastq.manybody.tdcis import TDCIS, channel_spectra
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, FEDVRGrid
    from ultrafastq.tdse3d.potentials import Coulomb, TruncatedPotential
    from ultrafastq.tdse3d.pulses import LibraryPulse
    from ultrafastq.tdse3d.tsurff import tsurff_spectrum
    TP = TruncatedPotential(Coulomb(1.0), 20.0, 5.0)
    ref = CentralPotentialReference(TP, FEDVRGrid(np.arange(0, 100.0 + 1e-9, 2.0), 10))
    p = LibraryPulse(0.005, 2.0, 4.0)
    E = np.linspace(1.0, 2.0, 11)
    first = _manybody_first_order(TP, p, E, -ref.energies[(1, 0)])
    out: dict = {"energies": [float(x) for x in E]}
    for post in (30.0, 90.0):
        e = TDCIS(ref, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=2, e_cut=15.0,
                  cap=(40.0, 5e-4, 2))
        T = p.tau + post
        run = e.run(p, np.linspace(0.0, T, int(round(T / 0.2)) + 1), surface=25.0, observe_every=100000)
        dP = list(channel_spectra(run["surface"], E, n_theta=12, refine=4)["channels"].values())[0]["dPdE"]
        out[f"tdcis_post_{post:.0f}"] = [float(x) for x in dP / first - 1]
    s = TDSE3DFEDVR(TP, l_max=3, bounds=np.arange(0, 160.0 + 1e-9, 2.0), order=10, r_abs=110.0, width=50.0, imag_ampl=5.0)
    rec = s.run(p, dt=0.05, pts_per_cycle=40, surface=25.0, post_time=90.0)["surface_record"]
    out["sae_post_90"] = [float(x) for x in tsurff_spectrum(rec, E, n_theta=16)["dPdE"] / first - 1]
    for k in ("tdcis_post_30", "tdcis_post_90", "sae_post_90"):
        out[k + "_max"] = float(np.max(np.abs(out[k])))
    out["setup"] = ("hydrogen with its Coulomb tail cut at 20 a.u. (TruncatedPotential, switched off from 15 a.u.), E0 = "
                    "0.005 a.u., omega = 2 a.u., four cycles; surface at 25 a.u.; E = 1-2 hartree")
    return out


def _manybody_xenon(hf0) -> dict:
    """The xenon 4d giant resonance at production settings: Hartree-Fock on 1052 points to 120 a.u.; holes 4d, 5s and 5p
    (m >= 0 by the mirror symmetry), waves l <= 3 of odd parity, particle orbitals below 10 hartree, the CAP from 70
    a.u. (eta 1e-3); 60-200 eV in 1 eV steps; with checks of the CAP strength and the energy cut, and the reduced grid
    of the record's check."""
    from ultrafastq.manybody.hartree_fock import atomic_grid, hartree_fock
    from ultrafastq.manybody.tdcis import TDCIS
    t0 = time.time()
    w_ev = np.arange(60.0, 200.0 + 1e-9, 1.0)
    w = w_ev / AU_EV
    hf = hartree_fock("Xe", grid=atomic_grid(54, 120.0, h_max=1.5), initial=hf0)
    holes = [(4, 2), (5, 0), (5, 1)]
    base = dict(l_max=3, parity=-1, e_cut=10.0, cap=(70.0, 1e-3, 2))
    models: dict = {}
    curves: dict = {}
    for name, cp, hs in (("none", "none", holes), ("intra", "intra", holes), ("full", "full", holes),
                         ("full_4d", "full", [(4, 2)])):
        e = TDCIS(hf, hs, coupling=cp, **base)
        H = e.hamiltonian_matrix()
        ps = e.partial_cross_sections(w, H=H)
        sl = np.asarray(ps["sigma_resolvent_mb"])
        sv = np.asarray(e.cross_section(w, form="velocity", H=H)["sigma_mb"])
        models[name] = {"length": _manybody_peak(w_ev, sl), "velocity": _manybody_peak(w_ev, sv), "dim": int(e.dim),
                        "flux_vs_resolvent": float(np.max(np.abs(np.asarray(ps["sigma_total_mb"]) - sl)) / np.max(sl)),
                        "partial_at_100_ev": {k: float(np.asarray(v)[w_ev == 100.0][0]) for k, v in ps["sigma_mb"].items()}}
        curves[name] = {"length": [float(x) for x in sl], "velocity": [float(x) for x in sv],
                        "partial": {k: [float(x) for x in v] for k, v in ps["sigma_mb"].items()}}
        print(f"xenon {name}: length {models[name]['length']['peak_ev']:.1f} eV, FWHM {models[name]['length']['fwhm_ev']}, "
              f"{models[name]['length']['height_mb']:.1f} Mb; velocity {models[name]['velocity']['peak_ev']:.1f} eV, "
              f"{models[name]['velocity']['height_mb']:.1f} Mb; dimension {e.dim}; {time.time() - t0:.0f} s", flush=True)
    conv: dict = {}
    for name, kw in (("eta_5e-4", dict(cap=(70.0, 5e-4, 2))), ("e_cut_12", dict(e_cut=12.0))):
        b = dict(base)
        b.update(kw)
        e = TDCIS(hf, holes, coupling="full", **b)
        conv[name] = dict(_manybody_peak(w_ev, np.asarray(e.cross_section(w)["sigma_mb"])), dim=int(e.dim))
    print("xenon convergence: " + "; ".join(f"{k} {v['peak_ev']:.1f} eV, {v['height_mb']:.2f} Mb" for k, v in conv.items())
          + f"; {time.time() - t0:.0f} s", flush=True)
    w2 = np.arange(60.0, 200.0 + 1e-9, 2.0)
    red: dict = {}
    for cp in ("none", "intra", "full"):
        e = TDCIS(hf0, holes, l_max=3, parity=-1, coupling=cp, e_cut=6.0, cap=(25.0, 1e-2, 2))
        red[cp] = _manybody_peak(w2, np.asarray(e.cross_section(w2 / AU_EV)["sigma_mb"]))
        red["dim"] = int(e.dim)
    p5s = np.asarray(curves["full"]["partial"]["5s"])
    hi = w_ev >= 120.0
    return {"hf": {"E": float(hf.total_energy), "n_points": int(hf.grid.n), "n_core": int(hf.n_core),
                   "eps": {f"{n}{'spdf'[l]}": float(v) for (n, l), v in hf.energies.items()},
                   "koopmans_4d_ev": float(-hf.energies[(4, 2)] * AU_EV)},
            "omega_ev": [float(x) for x in w_ev], "models": models, "curves": curves, "convergence": conv, "reduced": red,
            "full_5s_minimum": {"omega_ev": float(w_ev[hi][int(np.argmin(p5s[hi]))]), "sigma_mb": float(np.min(p5s[hi]))},
            "measured": {"peak_ev": 100.0, "fwhm_ev": 40.0,
                         "source": "Chen, Pabst, Karamatskou and Santra, Phys. Rev. A 91, 032503 (2015): a nearly symmetric "
                                   "hump centred around 100 eV with a width of about 40 eV (the measurements they cite, among "
                                   "them Becker et al., Phys. Rev. A 39, 3902 (1989) and Samson and Stolte, J. Electron "
                                   "Spectrosc. Relat. Phenom. 123, 265 (2002))"},
            "g2": {"peak_ev": 100.0, "peak_tol_ev": 15.0, "fwhm_ev": 40.0, "fwhm_tol_ev": 15.0},
            "setup": "xenon, Hartree-Fock on 1052 FE-DVR points to 120 a.u.; holes 4d, 5s and 5p (m >= 0 by the mirror "
                     "symmetry), waves l <= 3 of odd parity, particle orbitals below 10 hartree, CAP from 70 a.u. (eta "
                     "1e-3, quadratic); linear response, length form; 60-200 eV in 1 eV steps"}


def part_manybody() -> dict:
    t0 = time.time()
    out: dict = {}
    out["hf"], xe = _manybody_hf()
    print("Hartree-Fock: " + ", ".join(f"{k} {v['dE']:+.1e}" for k, v in out["hf"].items()) + f"; {time.time() - t0:.0f} s",
          flush=True)
    out["c1"] = _manybody_c1()
    print(f"Bit for bit {out['c1']['bitwise']}, remainder ratio {out['c1']['remainder_ratio']:.4f}; "
          f"{time.time() - t0:.0f} s", flush=True)
    out["c2"] = _manybody_c2()
    c2 = out["c2"]
    print(f"Identity {c2['identity']:.1e}, Crank-Nicolson order {c2['cn_order_dev']:.1e}, sigma {c2['sigma_length']:.1e} / "
          f"{c2['sigma_velocity']:.1e}, flux {c2['sigma_flux']:.1e}, tSURFF {c2['tsurff_vs_sae']:.1e}; {time.time() - t0:.0f} s",
          flush=True)
    out["so"] = _manybody_so()
    print(f"spin-orbital form: {out['so']['dipole']:.1e}; {time.time() - t0:.0f} s", flush=True)
    out["tsurff"] = _manybody_tsurff()
    ts = out["tsurff"]
    print(f"tSURFF against first order: TDCIS {ts['tdcis_post_30_max']:.1e} (30 a.u.), {ts['tdcis_post_90_max']:.1e} (90 a.u.); "
          f"SAE {ts['sae_post_90_max']:.1e}; {time.time() - t0:.0f} s", flush=True)
    out["xenon"] = x = _manybody_xenon(xe)
    full, intra, none = (x["models"][k]["length"] for k in ("full", "intra", "none"))
    out["c3"] = {"peak_full": full["peak_ev"], "peak_intra": intra["peak_ev"], "peak_none": none["peak_ev"],
                 "fwhm_full": full["fwhm_ev"], "fwhm_intra": intra["fwhm_ev"], "fwhm_none": none["fwhm_ev"],
                 "difference": intra["peak_ev"] - full["peak_ev"], "g2_full": _manybody_g2(full),
                 "g2_intra": _manybody_g2(intra), "g2_none": _manybody_g2(none),
                 "g2_reduced_full": _manybody_g2(x["reduced"]["full"]), "g2_reduced_intra": _manybody_g2(x["reduced"]["intra"])}
    cv = x["curves"]
    out["figure"] = {"omega_ev": x["omega_ev"], "none": cv["none"]["length"], "intra": cv["intra"]["length"],
                     "full": cv["full"]["length"], "full_velocity": cv["full"]["velocity"],
                     "measured_peak_ev": x["measured"]["peak_ev"], "measured_fwhm_ev": x["measured"]["fwhm_ev"]}
    print(f"Full {full['peak_ev']:.1f} eV ({full['fwhm_ev']} eV), intra {intra['peak_ev']:.1f} eV "
          f"({intra['fwhm_ev']} eV), none {none['peak_ev']:.1f} eV; G2 full {out['c3']['g2_full']}, intra "
          f"{out['c3']['g2_intra']}; done, {time.time() - t0:.0f} s", flush=True)
    return out


# -------------------------------------------------------------------------------------- orbits
def _orbits_pulse(n_cycles: float):
    """The pulse of the checks: sin^2 field envelope, omega = 0.057 a.u. (800 nm), 1e14 W/cm^2, CEP 0."""
    from ultrafastq.strong_field.orbits import Sin2Pulse
    return Sin2Pulse(_E0(1e14), 0.057, n_cycles)


def _orbits_measures(E, x, w, S, omega, lo, hi, ref=None) -> dict:
    """The measures of the hydrogen study (the same code as the record's): spectrum, envelope, ATI peaks, asymmetry,
    <cos^2 theta>, density; with ``ref`` M1-M5 (envelope rms of log10, peak shift, asymmetry, <cos^2 theta>, Hellinger)."""
    E, x, w, S = (np.asarray(a, float) for a in (E, x, w, S))
    m = (E >= lo) & (E <= hi)
    Eg, S = E[m], np.clip(S[m], 0.0, None)
    dPdE = 2 * np.pi * (S * w[None, :]).sum(1)
    dE = np.gradient(Eg)
    spec = dPdE / np.sum(dPdE * dE)
    k = max(int(round(omega / np.mean(np.diff(Eg)))), 1)
    env = np.convolve(spec, np.ones(k) / k, mode="same")
    pk = np.nonzero((spec[1:-1] > spec[:-2]) & (spec[1:-1] > spec[2:]))[0] + 1
    fw = (S[:, x > 0] * w[None, x > 0]).sum(1) @ dE
    bw = (S[:, x < 0] * w[None, x < 0]).sum(1) @ dE
    P2 = S * w[None, :] * dE[:, None]
    P2 = P2 / P2.sum()
    out = {"E": Eg, "spec": spec, "env": env, "peaks": Eg[pk], "asym": float((fw - bw) / (fw + bw)),
           "cos2": float(np.sum(P2 * x[None, :] ** 2)), "P2": P2}
    if ref is not None:
        sl = slice(k, -k)
        out["M1"] = float(np.sqrt(np.mean(np.log10(env[sl] / ref["env"][sl]) ** 2)))
        out["M2"] = (float(np.mean([np.min(np.abs(out["peaks"] - e)) for e in ref["peaks"]])) if out["peaks"].size
                     else None)
        out["M3"], out["M4"] = out["asym"], out["cos2"]
        out["M5"] = float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(P2 * ref["P2"])))))
    return out


def _orbits_kepler_starts() -> tuple:
    """Twelve unbound Coulomb orbits without close collisions (|L| > 0.5, E > 0.05; seed 1)."""
    rng = np.random.default_rng(1)
    r0 = rng.normal(size=(400, 2)) * 5
    v0 = rng.normal(size=(400, 2)) * 0.6
    L = r0[:, 0] * v0[:, 1] - r0[:, 1] * v0[:, 0]
    E = 0.5 * np.sum(v0**2, 1) - 1 / np.linalg.norm(r0, axis=1)
    sel = (np.abs(L) > 0.5) & (E > 0.05)
    return r0[sel][:12], v0[sel][:12]


def _orbits_identity() -> dict:
    """Cell coulomb-orbits-sfa-identity: the quantum orbits of Z = 0 against the saddle-point SFA, term by term (two cycles, three momenta)."""
    from ultrafastq.strong_field.orbits import coulomb_potential, coulomb_quantum_orbits, sfa_saddle_amplitudes
    P = _orbits_pulse(2)
    pz, px = np.array([0.3, -0.5, 0.6]), np.array([0.2, 0.1, 0.05])
    spa = sfa_saddle_amplitudes(P, 0.5, pz, px)
    cq = coulomb_quantum_orbits(P, 0.5, pz, px, potential=coulomb_potential(0.0), n_t0=12, n_pperp=12)
    worst, single, n_terms = 0.0, True, 0
    for i in range(pz.size):
        for h in range(spa["terms"].shape[1]):
            b = spa["terms"][i, h]
            sel = (cq["target"] == i) & (cq["family"] == h)
            if abs(b) > 1e-8 * abs(spa["M"][i]):
                n_terms += 1
                single = single and int(sel.sum()) == 1
                if sel.any():
                    worst = max(worst, float(np.max(np.abs(cq["amplitude"][sel] / b - 1))))
    return {"term_max_rel": worst, "one_orbit_per_term": bool(single), "n_terms": n_terms,
            "M_max_rel": float(np.max(np.abs(cq["M"] / spa["M"] - 1))),
            "J3D_minus_1": float(np.max(np.abs(cq["J3D"] - 1))), "types": sorted({int(v) for v in cq["type"]}),
            "nu": sorted({int(v) for v in cq["nu"]}), "n_orbits": int(cq["target"].size), "tolerance": 1e-6}


def _orbits_z_limit() -> dict:
    """The quantum orbits as Z -> 0 against the saddle-point SFA (two cycles, two momenta, Z = 1e-2, 1e-3, 1e-4)."""
    from ultrafastq.strong_field.orbits import coulomb_quantum_orbits, sfa_saddle_amplitudes
    P = _orbits_pulse(2)
    pz, px = np.array([0.3, -0.5]), np.array([0.2, 0.1])
    spa = sfa_saddle_amplitudes(P, 0.5, pz, px)["M"]
    dev = []
    for Z in (1e-2, 1e-3, 1e-4):
        cq = coulomb_quantum_orbits(P, 0.5, pz, px, potential=Z, n_t0=12, n_pperp=12, r_min_cut=1.0)
        dev.append(float(np.max(np.abs(cq["M"] / spa - 1))))
    return {"Z": [1e-2, 1e-3, 1e-4], "deviation": dev, "ratio": dev[1] / dev[2]}


def _orbits_spa_numerical() -> dict:
    """Cell saddle-sfa-numerical-sfa: the saddle-point SFA (orders 0 and 1) against the numerical SFA of semiclassical.sfa_photoelectrons."""
    from ultrafastq.semiclassical.sfa_photoelectrons import sfa_photoelectron_amplitudes
    from ultrafastq.strong_field.orbits import sfa_saddle_amplitudes
    P = _orbits_pulse(3)
    t = np.linspace(0, P.t_end, 12001)
    en = np.linspace(0.05, 1.6, 10) * P.Up
    an = np.array([0.0, 1.0, np.pi])
    num = sfa_photoelectron_amplitudes(P.Ez(t), t, 0.5, en, an, rescattering=False)["M0"]
    p = np.sqrt(2 * en)[:, None]
    err = []
    for order in (0, 1):
        M = sfa_saddle_amplitudes(P, 0.5, p * np.cos(an), p * np.sin(an), order=order)["M"]
        err.append(float(np.sqrt(np.sum(np.abs(M - num) ** 2) / np.sum(np.abs(num) ** 2))))
    E0 = math.sqrt(1e14 / 3.50944758e16)
    eps = math.sqrt((1 + (0.057 / E0) ** 2) * E0)
    return {"order0": err[0], "order1": err[1], "eps": eps, "tol_order0": eps, "tol_order1": 0.5 * eps**2}


def _orbits_kepler() -> dict:
    """The integrator and the Kepler asymptote (the record's check 4)."""
    from ultrafastq.strong_field.orbits import kepler_asymptotics, propagate
    r0, v0 = _orbits_kepler_starts()
    k0 = kepler_asymptotics(r0, v0, 1.0, t=0.0)
    inv, ph, dev = [], [], []
    for T in (1e3, 1e4):
        o = propagate(None, 1.0, 0.0, r0, v0, T, rtol=1e-12, atol=1e-14)
        kT = kepler_asymptotics(o["r"], o["v"], 1.0, t=T)
        inv.append(float(np.max(np.abs(kT["p"] - k0["p"]))))
        ph.append(float(np.max(np.abs(o["phase"] + kT["phase"] - k0["phase"]))))
        dev.append(np.abs(o["v"] - k0["p"]).max(axis=1))
    J = kepler_asymptotics(r0, v0, 1.0, jacobian=True)["jacobian"]
    h, x = 1e-6, np.concatenate([r0, v0], 1)
    jac = 0.0
    for j in range(4):
        xp, xm = x.copy(), x.copy()
        xp[:, j] += h
        xm[:, j] -= h
        fd = (kepler_asymptotics(xp[:, :2], xp[:, 2:], 1.0)["p"] - kepler_asymptotics(xm[:, :2], xm[:, 2:], 1.0)["p"]) / (2 * h)
        jac = max(jac, float(np.max(np.abs(fd - J[:, :, j]))))

    def energy(r, v):
        return 0.5 * np.sum(v**2, 1) - 1 / np.linalg.norm(r, axis=1)
    o = propagate(None, 1.0, 0.0, r0, v0, 300.0, rtol=1e-11, atol=1e-13)
    P = _orbits_pulse(2)
    fw = propagate(P, 1.0, 20.0, r0, v0, P.t_end, rtol=1e-11, atol=1e-13)
    bw = propagate(P, 1.0, P.t_end, fw["r"], fw["v"], 20.0, phase0=fw["phase"], rtol=1e-11, atol=1e-13)
    return {"invariant": max(inv), "phase": max(ph), "ratio": float(np.median(dev[0] / dev[1])), "jacobian": jac,
            "jacobian_scale": max(1.0, float(np.abs(J).max())),
            "energy": float(np.max(np.abs(energy(o["r"], o["v"]) / energy(r0, v0) - 1))),
            "reversal_r": float(np.max(np.abs(bw["r"] - r0))), "reversal_v": float(np.max(np.abs(bw["v"] - v0))),
            "reversal_phase": float(np.max(np.abs(bw["phase"])))}


def _orbits_subbarrier() -> dict:
    """The sub-barrier Coulomb integral in a constant field against the ADK factor (2 kappa^3/F)^(Z/kappa)."""
    from ultrafastq.strong_field.orbits import subbarrier_coulomb

    class Static:
        """A constant field F along z: A_z = -F t, alpha_z = -F t^2 / 2 (complex t)."""

        def __init__(self, F):
            self.F = F

        def Az(self, t):
            return -self.F * np.asarray(t)

        def alpha_z(self, t):
            return -0.5 * self.F * np.asarray(t) ** 2
    cases = ((0.5, 1.0, 0.05), (0.9036, 1.0, 0.08), (0.5792, 2.0, 0.04))
    dev = []
    for Ip, Z, F in cases:
        kappa = math.sqrt(2 * Ip)
        C = subbarrier_coulomb(Static(F), np.array([10.0 + 1j * kappa / F]), 0.0, F * 10.0, Ip, Z)
        dev.append(float(abs(np.exp(1j * C[0]) / (2 * kappa**3 / F) ** (Z / kappa) - 1)))
    return {"cases": [list(c) for c in cases], "deviation": dev, "max": max(dev)}


def _orbits_drift() -> dict:
    """SCTS with Z = 0 (two cycles, 40 orbits per start): the simple-man drift, J = 1, nu = 0 and the SFA action."""
    from ultrafastq.strong_field.orbits import coulomb_potential, scts_ensemble
    P = _orbits_pulse(2)
    out = {}
    for init in ("adk", "nonadiabatic"):
        ens = scts_ensemble(P, 0.5, 40, potential=coulomb_potential(0.0), initial=init, prefactor=True, rtol=1e-11,
                            atol=1e-13, rng=np.random.default_rng(3))
        g = ens["good"]
        drift = np.stack([ens["v0"][:, 0], ens["v0"][:, 1] - P.Az(ens["t0"])], 1)
        r = {"n_good": int(g.sum()), "drift": float(np.max(np.abs(ens["p"][g] - drift[g]))),
             "J3D_minus_1": float(np.max(np.abs(ens["J3D"][g] - 1))), "nu_zero": bool(np.all(ens["nu"][g] == 0))}
        if init == "adk":
            p, t0 = ens["p"][g], ens["t0"][g]
            S = (0.5 * np.sum(p**2, 1) + 0.5) * t0 + p[:, 1] * P.alpha_z(t0) + 0.5 * P.intA2(t0)
            r["p_par"] = float(np.max(np.abs(p[:, 1] + P.Az(t0))))
            r["phase"] = float(np.max(np.abs(ens["phase"][g] - S)))
        out[init] = r
    return out


def _orbits_tdse3d_json(E, sp: dict, ionization: float, depletion: float, E_init: float) -> dict:
    """The JSON of part_orbits_tdse3d from the tSURFF spectrum ``sp`` (tdse3d.tsurff_spectrum) on the energies ``E``."""
    return {"setup": "hydrogen, 800 nm (omega = 0.057 a.u.), 1e14 W/cm^2, four-cycle sin^2 field pulse (LibraryPulse), CEP 0; "
                     "TDSE3D, length gauge, l_max 70, dr 0.1 a.u., absorber from 70 a.u. (width 80); the Coulomb potential "
                     "switched off between 30 and 40 a.u. (TruncatedPotential(Coulomb(1), 40, 10)); dt 0.05, 200 points per "
                     "cycle; tSURFF at 40 a.u. with 400 a.u. of free propagation, 160 energies, 48 Gauss-Legendre angles",
            "intensity_wcm2": 1e14, "omega": 0.057, "n_cycles": 4, "E0": _E0(1e14),
            "solver": {"l_max": 70, "dr": 0.1, "r_abs": 70.0, "width": 80.0, "gauge": "length", "r_cut": 40.0,
                       "cut_width": 10.0, "dt": 0.05, "pts_per_cycle": 200, "surface": 40.0, "post_time": 400.0,
                       "n_theta": 48},
            "E_init": float(E_init), "ionization": float(ionization), "depletion": float(depletion),
            "yield": float(sp["yield"]), "energies": [float(v) for v in E],
            "cos_theta": [float(v) for v in np.asarray(sp["cos_theta"])], "weights": [float(v) for v in np.asarray(sp["weights"])],
            "dPdE": [float(v) for v in np.asarray(sp["dPdE"])],
            "dPdE_dOmega": [[float(v) for v in row] for row in np.asarray(sp["dPdE_dOmega"])]}


def part_orbits_tdse3d() -> dict:
    """Hydrogen's 3D TDSE photoelectron spectrum of the Coulomb-orbit study (the run: 32 minutes of propagation and 60 of tSURFF,
    wall time on the shared machine)."""
    from ultrafastq.tdse3d import TDSE3D, Coulomb, LibraryPulse, TruncatedPotential, tsurff_spectrum
    t0 = time.time()
    s = TDSE3D(TruncatedPotential(Coulomb(1.0), 40.0, 10.0), l_max=70, dr=0.1, r_abs=70.0, width=80.0, gauge="length")
    r = s.run(LibraryPulse(_E0(1e14), 0.057, n_cycles=4), dt=0.05, pts_per_cycle=200, surface=40.0, post_time=400.0)
    print(f"hydrogen 3D TDSE: ionization {r['ionization_fraction']:.6f}, depletion {r['ground_state_depletion']:.6f}; "
          f"{time.time() - t0:.0f} s", flush=True)
    E = np.linspace(0.004, 0.85, 160)
    sp = tsurff_spectrum(r["surface_record"], E, n_theta=48)
    print(f"tSURFF: yield {sp['yield']:.6f}; {time.time() - t0:.0f} s", flush=True)
    return _orbits_tdse3d_json(E, sp, r["ionization_fraction"], r["ground_state_depletion"], s.E_init)


#: argon's classical ensembles (x of 4.25e14 W/cm^2, peak intensity, orbits, seed) as run for the engines' records
_orbits_argon_runs = ((0.35, 1.487624e14, 60000, 31), (0.5, 2.125178e14, 40000, 21), (0.7, 2.975249e14, 60000, 31))


def _orbits_argon_sums(ens: dict, Up: float) -> dict:
    """The weighted yields of a classical ensemble in the cones of 10 and 20 degrees about the axis (both directions):
    direct (E <= 2 U_p) and plateau (4-8 U_p), with their relative statistical errors and the plateau's orbit count."""
    p, g, w = ens["p"], ens["good"], ens["weight"]
    pp = np.sqrt(np.sum(np.nan_to_num(p) ** 2, 1))
    E = 0.5 * pp**2
    c = np.abs(np.nan_to_num(p[:, 1]) / np.where(pp > 0, pp, 1.0))
    out = {"good": int(g.sum())}
    for th in (10.0, 20.0):
        cone = g & (c >= math.cos(math.radians(th)))
        d, pl = cone & (E <= 2 * Up), cone & (E >= 4 * Up) & (E <= 8 * Up)
        out[f"cone{th:g}"] = {"direct": float(w[d].sum()), "direct_rel_err": float(np.sqrt((w[d] ** 2).sum()) / w[d].sum()),
                              "plateau": float(w[pl].sum()),
                              "plateau_rel_err": float(np.sqrt((w[pl] ** 2).sum()) / max(w[pl].sum(), 1e-300)),
                              "n_plateau": int(pl.sum()), "ratio": float(w[pl].sum() / w[d].sum())}
    return out


def part_orbits_argon() -> dict:
    """Argon (Tong-Lin), 800 nm, eight cycles, the intensities of the photoelectron and bunching runs: classical ensembles
    from the quasi-static ADK start (weight sampling) with the full potential and with its Coulomb tail screened at 1
    a.u. (about 32 CPU minutes)."""
    from ultrafastq.strong_field.orbits import Sin2Pulse, scts_ensemble, tong_lin_potential
    t0 = time.time()
    out = {"setup": "argon (Tong-Lin, I_p = 0.5792), 800 nm (omega = 0.057 a.u.), eight-cycle sin^2 field pulse, x * 4.25e14 "
                    "W/cm^2 (the photoelectron and bunching runs of 2026-10-10); classical ensembles (strong_field.orbits.scts_ensemble, incoherent), "
                    "quasi-static ADK start with the exit along the field, m = 0, weight sampling, rtol 1e-8; the full "
                    "potential and the potential with its Coulomb tail screened at 1 a.u. (the SFA's first-Born core); "
                    "yields in cones of 10 and 20 degrees about the axis (both directions): direct E <= 2 U_p, plateau "
                    "4-8 U_p",
           "Ip": 0.5792, "omega": 0.057, "n_cycles": 8, "cones_deg": [10.0, 20.0], "direct_band_Up": [0.0, 2.0],
           "plateau_band_Up": [4.0, 8.0], "runs": {}}
    for x, intensity, n, seed in _orbits_argon_runs:
        P = Sin2Pulse(_E0(intensity), 0.057, 8)
        row = {"x": x, "intensity": intensity, "Up": P.Up, "n": n, "seed": seed}
        for tag, pot in (("full", tong_lin_potential("Ar")), ("screened", tong_lin_potential("Ar", 1.0))):
            ens = scts_ensemble(P, 0.5792, n, potential=pot, initial="adk", sampling="weight",
                                rng=np.random.default_rng(seed), rtol=1e-8, atol=1e-10)
            row[tag] = _orbits_argon_sums(ens, P.Up)
            print(f"argon x = {x:g}, {tag}: {row[tag]['good']} good orbits, plateau/direct (20 deg) "
                  f"{row[tag]['cone20']['ratio']:.5f}; {time.time() - t0:.0f} s", flush=True)
        out["runs"][f"x{x:g}"] = row
    return out


def _orbits_checks() -> dict:
    """The record's checks 1-6 at its settings (the SM numbers)."""
    return {"identity": _orbits_identity(), "z_limit": _orbits_z_limit(), "spa_numerical": _orbits_spa_numerical(),
            "kepler": _orbits_kepler(), "subbarrier": _orbits_subbarrier(), "drift": _orbits_drift()}


def _orbits_hydrogen(tdse: dict) -> dict:
    """Hydrogen against the 3D TDSE: the quantum orbits with the full Coulomb potential and with the TDSE's truncated
    one, and the saddle-point SFA, on the orbits' grid (the TDSE's energies 0.02-0.46 a.u., every third, and its angles,
    every fourth); the measures M1-M5 on the direct electrons; the regression's partial sums."""
    from ultrafastq.strong_field.orbits import (
        coulomb_quantum_orbits,
        sfa_saddle_amplitudes,
        truncated_coulomb_potential,
    )
    P = _orbits_pulse(4)
    Ip, lo, hi = 0.5, 0.02, 2 * P.Up
    E = np.asarray(tdse["energies"], float)
    x = np.asarray(tdse["cos_theta"], float)
    S = np.asarray(tdse["dPdE_dOmega"], float)
    th = np.arccos(x)
    ie = np.nonzero((E >= 0.02) & (E <= 0.46))[0][::3]
    ia = np.arange(1, x.size, 4)
    EE, TT = np.meshgrid(E[ie], th[ia], indexing="ij")
    p = np.sqrt(2 * EE)
    pz, px = p * np.cos(TT), p * np.sin(TT)
    pmax = float(1.5 * px.max() + 0.5)
    xs = x[ia]
    o = np.argsort(xs)
    xs = xs[o]
    ws = np.gradient(xs)
    ref = _orbits_measures(E[ie], xs, ws, S[np.ix_(ie, ia)][:, o], 0.057, lo, hi)
    full = _orbits_measures(E, x, np.asarray(tdse["weights"], float), S, 0.057, lo, hi)
    h = {"setup": "hydrogen, 800 nm (omega = 0.057 a.u.), 1e14 W/cm^2, four-cycle sin^2 field pulse, CEP 0; final momenta "
                  "on the TDSE's grid (energies 0.02-0.46 a.u., every third; angles, every fourth); quantum orbits from a "
                  "40 x 48 forward grid per half-cycle family, Newton to 1e-9, orbits within 1 a.u. of the nucleus left out "
                  "(hard recollisions); measures on the direct electrons, 0.02 a.u. <= E <= 2 U_p",
         "omega": 0.057, "Up": P.Up, "window": [lo, hi], "ie": [int(v) for v in ie], "ia": [int(v) for v in ia],
         "n_momenta": int(pz.size), "pperp_max": pmax, "criteria": {"M1": 0.3, "M3": 0.1, "M5": 0.2},
         "tdse": {"asym": ref["asym"], "cos2": ref["cos2"], "n_peaks": int(ref["peaks"].size),
                  "density": [[float(v) for v in row] for row in S[np.ix_(ie, ia)]]},
         "tdse_full_grid": {"asym": full["asym"], "cos2": full["cos2"], "n_peaks": int(full["peaks"].size),
                            "peaks": [float(v) for v in full["peaks"]]},
         "models": {}}
    spectra = {"tdse": ref["spec"]}
    regression = None
    for name, pot in (("cqsfa_full", 1.0), ("cqsfa_truncated", truncated_coulomb_potential(1.0, 40.0, 10.0)), ("sfa", None)):
        c0 = time.process_time()
        if pot is None:
            M, st = sfa_saddle_amplitudes(P, Ip, pz, px, order=1)["M"], {}
        else:
            cq = coulomb_quantum_orbits(P, Ip, pz, px, potential=pot, n_t0=40, n_pperp=48, r_min_cut=1.0)
            M = cq["M"]
            a2 = np.abs(cq["amplitude"]) ** 2
            st = {"n_orbits": int(cq["target"].size), "n_seeds": int(cq["n_seeds"]),
                  "converged_fraction": float(cq["converged_fraction"]),
                  "types": [int(np.sum(cq["type"] == k)) for k in (1, 2, 3, 4)],
                  "type_share": [float(a2[cq["type"] == k].sum() / a2.sum()) for k in (1, 2, 3, 4)],
                  "maslov": [int(np.sum(cq["nu"] == k)) for k in range(int(cq["nu"].max()) + 1)],
                  "family_share": [float(a2[cq["family"] == k].sum() / a2.sum()) for k in range(len(cq["families"]))]}
            if name == "cqsfa_full":
                fam = int(np.argmax(st["family_share"]))
                tg = [(2, 6), (10, 3), (20, 9)]
                part = [complex(cq["amplitude"][(cq["target"] == i * ia.size + j) & (cq["family"] == fam)].sum())
                        for i, j in tg]
                regression = {"targets": [list(t) for t in tg], "p_par": [float(pz[i, j]) for i, j in tg],
                              "p_perp": [float(px[i, j]) for i, j in tg], "family": fam, "pperp_max": pmax,
                              "partial_re": [v.real for v in part], "partial_im": [v.imag for v in part],
                              "n_orbits": [int(np.sum((cq["target"] == i * ia.size + j) & (cq["family"] == fam)))
                                           for i, j in tg]}
                if min(regression["n_orbits"]) < 1:
                    raise SystemExit("part_orbits: a regression momentum has no orbit of the dominant family")
        dens = (np.sqrt(2 * E[ie])[:, None] * np.abs(M) ** 2)[:, o]
        r = _orbits_measures(E[ie], xs, ws, dens, 0.057, lo, hi, ref)
        spectra[name] = r["spec"]
        h["models"][name] = {"M_re": [[float(v) for v in row] for row in M.real],
                             "M_im": [[float(v) for v in row] for row in M.imag],
                             "measures": {k: r[k] for k in ("M1", "M2", "M3", "M4", "M5")}, **st}
        mm = h["models"][name]["measures"]
        print(f"hydrogen {name}: M1 {mm['M1']:.3f}, M3 {mm['M3']:.3f} (3D {ref['asym']:.3f}), M4 {mm['M4']:.3f} "
              f"(3D {ref['cos2']:.3f}), M5 {mm['M5']:.3f}; {time.process_time() - c0:.0f} s CPU", flush=True)
    h["regression"] = regression
    h["spectra"] = {"energy": [float(v) for v in ref["E"]], **{k: [float(v) for v in s] for k, s in spectra.items()}}
    return h


def _orbits_argon(ar: dict, r8: dict, plateau: dict) -> dict:
    """Cell coulomb-orbits-argon-plateau from the classical ensembles (orbits_argon.json) and the 3D TDSE of the photoelectron and bunching runs;
    the regression ensemble."""
    from ultrafastq.strong_field.orbits import Sin2Pulse, scts_ensemble, tong_lin_potential
    rows = {}
    for key, run in ar["runs"].items():
        k8 = f"x{run['x']:g}_length_dt1"
        td = float(r8["runs"][k8]["plateau_over_direct_4_8"])
        row = {"x": run["x"], "n": run["n"], "tdse3d": td, "gap_3d_over_qrs": float(plateau[k8]["ratio_3d_over_qrs"]),
               "sfa_tonglin": float(r8["sfa"][f"x{run['x']:g}_tonglin_depl"]["plateau_over_direct_4_8"])}
        for c in ("cone10", "cone20"):
            a, b = run["full"][c], run["screened"][c]
            ea, eb = math.hypot(a["plateau_rel_err"], a["direct_rel_err"]), math.hypot(b["plateau_rel_err"], b["direct_rel_err"])
            row[c] = {"full": a["ratio"], "full_rel_err": ea, "screened": b["ratio"], "screened_rel_err": eb,
                      "enhancement": a["ratio"] / b["ratio"], "enhancement_rel_err": math.hypot(ea, eb),
                      "plateau_yield_ratio": a["plateau"] / b["plateau"], "direct_yield_ratio": a["direct"] / b["direct"],
                      "full_over_3d": a["ratio"] / td, "screened_over_3d": b["ratio"] / td}
        rows[key] = row
    worst = max(abs(math.log10(rw[c]["full_over_3d"])) for rw in rows.values() for c in ("cone10", "cone20"))
    intensity = 2.125178e14
    ens = scts_ensemble(Sin2Pulse(_E0(intensity), 0.057, 8), 0.5792, 100, potential=tong_lin_potential("Ar"), initial="adk",
                        sampling="weight", rng=np.random.default_rng(5), rtol=1e-8, atol=1e-10)
    g = np.asarray(ens["good"], bool)
    reg = {"intensity": intensity, "n": 100, "seed": 5, "good": [bool(v) for v in g],
           "weight": [float(v) if np.isfinite(v) else None for v in ens["weight"]],
           "p": [[float(v[0]), float(v[1])] if ok else None for v, ok in zip(ens["p"], g)],
           "r_min": [float(v) if ok and np.isfinite(v) else None for v, ok in zip(ens["r_min"], g)]}
    return {"setup": ar["setup"], "rows": rows, "max_abs_log10": worst, "tolerance_log10": math.log10(3.0),
            "regression": reg}


def part_orbits() -> dict:
    """The record's numbers, its four cells, the SM paragraph and panel (b) of fig:phasebatoms, from the checks, the
    quantum-orbit map of hydrogen (about 4 CPU minutes) and the shipped sub-parts orbits_tdse3d and orbits_argon."""
    t0 = time.time()
    data = ROOT / "src" / "ultrafastq" / "benchmarks" / "data"
    sub = {}
    for name in ("tdse3d", "argon"):
        f = data / "engines" / f"orbits_{name}.json"
        if not f.exists():
            raise SystemExit(f"part_orbits needs {f.name} (harness.py orbits --part-sub {name})")
        sub[name] = json.loads(f.read_text(encoding="utf-8"))
    out: dict = {"checks": _orbits_checks()}
    ch = out["checks"]
    print(f"checks: identity {ch['identity']['term_max_rel']:.1e}, Z -> 0 ratio {ch['z_limit']['ratio']:.2f}, SPA "
          f"{ch['spa_numerical']['order1']:.4f}, Kepler {ch['kepler']['phase']:.1e}, sub-barrier {ch['subbarrier']['max']:.1e}, "
          f"drift {max(ch['drift']['adk']['drift'], ch['drift']['nonadiabatic']['drift']):.1e}; {time.time() - t0:.0f} s",
          flush=True)
    out["hydrogen"] = h = _orbits_hydrogen(sub["tdse3d"])
    r8 = json.loads((data / "long_runs/2026-10-10_bunching_photoelectrons.json").read_text(encoding="utf-8"))["r8_2"]
    pl = json.loads((data / "engine_cells_sfa.json").read_text(encoding="utf-8"))["qrs"]["plateau_rescore"]
    out["argon"] = a = _orbits_argon(sub["argon"], r8, pl)
    print("argon: classical over 3D " + ", ".join(f"{r['cone20']['full_over_3d']:.2f}" for r in a["rows"].values())
          + "; tail enhancement " + ", ".join(f"{r['cone20']['enhancement']:.2f}" for r in a["rows"].values())
          + f"; max |log10| {a['max_abs_log10']:.3f}; {time.time() - t0:.0f} s", flush=True)
    sp = h["spectra"]
    out["figure"] = {"energy_ev": [v * AU_EV for v in sp["energy"]], "tdse": [v / AU_EV for v in sp["tdse"]],
                     "cqsfa": [v / AU_EV for v in sp["cqsfa_full"]], "sfa": [v / AU_EV for v in sp["sfa"]],
                     "Up_ev": h["Up"] * AU_EV, "n_momenta": h["n_momenta"]}
    return out


# ----------------------------------------------------------------------------------- nondipole
def _nondipole_closed_forms(gam: float) -> tuple:
    """The c -> inf closed forms of (c p_z - A(t_0)^2/2)/(I_p/3) at the Keldysh parameter gam (A(t_0) the vector potential
    at ionization): circular polarization on the ring |p| = |A| (y = 2 asinh(gam/2)), at the maximum of the distribution
    (sinh y/y = p/A with gam^2 = 2 r cosh y - r^2 - 1, r = p/A) and linear polarization at p = 0 (x = asinh gam)."""
    y = 2 * math.asinh(gam / 2)
    ring = 6 * (math.sinh(y) / y - 1) / gam**2
    x = math.asinh(gam)
    lin = 1.5 * (math.sinh(2 * x) / (2 * x) - 1) / math.sinh(x) ** 2

    def g2(yy):
        rr = math.sinh(yy) / yy
        return 2 * rr * math.cosh(yy) - rr * rr - 1
    lo, hi = 1e-8, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g2(mid) < gam * gam else (lo, mid)
    yj = 0.5 * (lo + hi)
    r = math.sinh(yj) / yj
    return ring, 6 * (r * r - 1) / gam**2, lin


def _nondipole_forward(pulse, Z: float, Ip: float, te, ve, a_e) -> tuple:
    """Trajectories from known exits (r_e = -(I_p/|F|) F/|F|, velocities ve, vector potentials a_e at te) propagated
    forward by scipy's DOP853 (rtol = atol = 1e-13) to the end of the pulse plus 40 a.u."""
    from scipy.integrate import solve_ivp
    Fe = pulse.field_vector(te)
    nF = np.linalg.norm(Fe, axis=1)
    re = -(Ip / nF)[:, None] * Fe / nF[:, None]

    def rhs(t, yy):
        Fv = pulse.field_vector(np.array([t]))[0]
        return np.concatenate([yy[3:6], -Fv - Z * yy[:3] / np.linalg.norm(yy[:3]) ** 3, -Fv])
    fin = [solve_ivp(rhs, (te[i], pulse.tau + 40.0), np.concatenate([re[i], ve[i], a_e[i]]), method="DOP853", rtol=1e-13,
                     atol=1e-13).y[:, -1] for i in range(te.size)]
    return re, np.array(fin)


def _nondipole_moments(pulse, A: float, F: float, Ip: float, nu: float, n: int) -> dict:
    """<p_z>, <E> and <p_perp^2> of the circular distribution of a monochromatic field at c = 137.036 (prefactor with nu)
    on an n x n Gauss-Legendre grid of +-10 widths sqrt(F/(2 kappa)) about |p_perp| = 1.1 A and p_z = 0 (the cylindrical
    Jacobian included; the distribution does not depend on the azimuth)."""
    from ultrafastq.strong_field.nondipole import C_LIGHT, direct_amplitude
    wid = math.sqrt(F / (2 * math.sqrt(2 * Ip)))
    x, wx = np.polynomial.legendre.leggauss(n)
    pp, wpp = 1.1 * A + 10 * wid * x, 10 * wid * wx
    keep = pp > 0
    pp, wpp = pp[keep], wpp[keep]
    P, Z = np.meshgrid(pp, 10 * wid * x, indexing="ij")
    ld = direct_amplitude(pulse, np.stack([P.ravel(), 0 * P.ravel(), Z.ravel()], 1), Ip, c=C_LIGHT, nu=nu)["log_density"]
    wgt = np.exp(ld.reshape(P.shape) - ld.max()) * P * wpp[:, None] * (10 * wid * wx)[None, :]
    nrm = float(wgt.sum())
    return {"pz": float((wgt * Z).sum()) / nrm, "energy": float((wgt * 0.5 * (P * P + Z * Z)).sum()) / nrm,
            "p_perp2": float((wgt * P * P).sum()) / nrm}


def part_nondipole() -> dict:
    from ultrafastq.strong_field.nondipole import (
        C_LIGHT,
        PlaneWavePulse,
        circular_ridge_exponent,
        direct_amplitude,
        distribution_peak,
        linear_offset_exponent,
        longitudinal_peak,
        saddle_points,
    )
    from ultrafastq.strong_field.radiation_pressure import radiation_pressure_coherent
    from ultrafastq.tdse3d.attoclock import (
        asymptotic_momentum,
        attoclock_analysis,
        backpropagate,
        field_peak_time,
        offset_angle,
        rotation_sense,
        vector_potential_from_field,
    )
    from ultrafastq.tdse3d.polarized import PolarizedPulse
    out: dict = {}
    chk: dict = {}
    Ip, kappa = 0.5, 1.0
    # the checks of engines_nondipole, as the validator computes them
    w, F = 0.057, 0.06
    A = F / w
    pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
    w_dip, w_137 = 0.0, 0.0
    for c in (None, math.inf, 137.0):
        g_c = 0.0 if c is None or math.isinf(c) else 1.0 / c
        for p in ([0.9, 0.2, 0.05], [1.3, -0.4, -0.1], [-0.5, 0.8, 0.2]):
            pp, php, pz = math.hypot(p[0], p[1]), math.atan2(p[1], p[0]), p[2]
            g = 1 + pz * g_c
            y = math.acosh((pp**2 + pz**2 + kappa**2 + g * A * A) / (2 * g * pp * A))
            t = (php + math.pi + 1j * y) / w
            t = (t.real % (2 * math.pi / w)) + 1j * t.imag
            S = (pp**2 + pz**2 + kappa**2) / 2 * t + g * (A * A / 2 * t + pp * A / w * (np.sin(w * t - php) + math.sin(php)))
            S2 = 1j * g * pp * A * w * math.sinh(y)
            amp = 1j * math.sqrt(kappa / (2 * math.pi)) * (-1j * S2) ** -0.5 * np.exp(1j * S)
            ss = saddle_points(pul, np.array(p), Ip, c=c)
            M = direct_amplitude(pul, np.array(p), Ip, c=c)["amplitude"][0]
            dev = max(abs(ss.times[ss.valid][0] - t) / abs(t), abs(ss.action[ss.valid][0] - S) / abs(S),
                      abs(ss.s2[ss.valid][0] - S2) / abs(S2), abs(M - amp) / abs(amp))
            if g_c == 0.0:
                w_dip = max(w_dip, dev)
            else:
                w_137 = max(w_137, dev)
    chk["dipole_limit"] = {"worst": float(max(w_dip, w_137)), "worst_dipole": float(w_dip), "worst_137": float(w_137),
                           "tolerance": 1e-11, "field": F, "omega": w, "Ip": Ip}
    rng = np.random.default_rng(1)
    P = np.column_stack([rng.uniform(-1.0, 1.0, 12), rng.uniform(-1.0, 1.0, 12), rng.uniform(-0.3, 0.3, 12)])
    ratios = []
    for eps, how, a0 in ((0.0, "field", 0.08), (0.5, "vector_potential", 0.08 / 0.057), (1.0, "field", 0.08)):
        p2 = PlaneWavePulse.sin2(a0, 0.057, 3, ellipticity=eps, defined_by=how)
        M0 = direct_amplitude(p2, P, Ip, c=None)["amplitude"]
        e1, e2 = (np.max(np.abs(direct_amplitude(p2, P, Ip, c=c)["amplitude"] - M0) / np.abs(M0)) for c in (1e3, 2e3))
        ratios.append(float(e1 / e2))
    chk["one_over_c"] = {"ratios": ratios, "ellipticities": [0.0, 0.5, 1.0], "c": [1e3, 2e3]}
    print(f"dipole limit: {w_dip:.1e} (c -> inf), {w_137:.1e} (c = 137); 1/c ratios " + ", ".join(f"{r:.4f}" for r in ratios),
          flush=True)
    c, gam, F = 1e6, 0.2, 0.05
    w = gam * F / kappa
    A = F / w
    pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
    pz = longitudinal_peak(pul, [A, 0.0], Ip, c=c, prefactor=False)
    chk["ring"] = {"gamma": gam, "offset": (c * pz - A * A / 2) / (Ip / 3), "series": 1 - gam**2 / 30,
                   "coherent_law": (pz - radiation_pressure_coherent(2 * w**2 * A**2, Ip, w) * C_LIGHT / c) / (Ip / (3 * c)),
                   "closed_form": abs(pz - circular_ridge_exponent(A, A, Ip, c))}
    gam = 0.1
    w = gam * F / kappa
    A0 = F / w
    lin = PlaneWavePulse.monochromatic(A0, w, cep=-math.pi / 2)
    pz = longitudinal_peak(lin, [0.0, 0.0], Ip, c=c, prefactor=False, window=(-0.5 * math.pi / w, 0.5 * math.pi / w))
    chk["linear"] = {"gamma": gam, "offset": c * pz / (Ip / 3), "series": 1 - 2 * gam**2 / 15,
                     "closed_form": abs(pz - linear_offset_exponent(A0, Ip, c))}
    gam = 0.2
    w = gam * F / kappa
    A = F / w
    pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
    dp = distribution_peak(pul, 0.3, Ip, c=c, prefactor=False)
    chk["joint"] = {"gamma": gam, "ratio": (dp["p_perp"] ** 2 - A * A) / (2 * Ip / 3),
                    "offset": (c * dp["pz"] - A * A / 2) / (Ip / 3)}
    print(f"maxima: ring {chk['ring']['offset']:.7f} (coherent law {chk['ring']['coherent_law']:+.5f}), linear "
          f"{chk['linear']['offset']:.7f}, joint {chk['joint']['ratio']:.6f}", flush=True)
    devs = []
    for F6, g6 in ((0.04, 0.1), (0.02, 0.1 / math.sqrt(2))):
        w = g6 * F6 / kappa
        A = F6 / w
        pc = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
        wid = math.sqrt(F6 / (2 * kappa))
        x, wx = np.polynomial.legendre.leggauss(41)
        Pp, Pz = np.meshgrid(A + 8 * wid * x, 8 * wid * x, indexing="ij")
        dens = direct_amplitude(pc, np.stack([Pp.ravel(), 0 * Pp.ravel(), Pz.ravel()], 1), Ip, c=None)["density"].reshape(Pp.shape)
        rate = 2 * math.pi * np.sum(dens * Pp * (8 * wid * wx)[:, None] * (8 * wid * wx)[None, :]) / (2 * math.pi / w)
        devs.append(float(rate / (F6 / (2 * kappa) * math.exp(-2 * kappa**3 / (3 * F6) * (1 - g6**2 / 15))) - 1))
    chk["static_rate"] = {"remainders": devs, "ratio": devs[1] / devs[0], "fields": [0.04, 0.02], "gammas": [0.1, 0.1 / math.sqrt(2)]}
    print(f"static rate: remainders {devs[0]:+.4f}, {devs[1]:+.4f}", flush=True)
    pulse = PolarizedPulse(0.0755, 0.057, 2, eps=1.0)
    tp = field_peak_time(pulse, 0.0, pulse.tau)
    sense = rotation_sense(pulse, tp)
    exits = {}
    te = tp + np.array([-20.0, -7.0, 0.0, 6.0, 18.0])
    perp = np.cross(np.array([0.0, 0.0, 1.0]), pulse.field_vector(te) / np.linalg.norm(pulse.field_vector(te), axis=1)[:, None])
    ve = np.linspace(-0.2, 0.2, te.size)[:, None] * perp
    for Z in (0.0, 1.0):
        re, fin = _nondipole_forward(pulse, Z, Ip, te, ve, np.array([vector_potential_from_field(pulse, [x], 0.0)[0] for x in te]))
        res = backpropagate(fin[:, :3], fin[:, 3:6], pulse.tau + 40.0, pulse, t_stop=0.0, charge=Z, rtol=1e-11, atol=1e-13,
                            vector_potential_final=fin[:, 6:9])
        th = offset_angle(asymptotic_momentum(fin[:, :3], fin[:, 3:6], Z), res.drift_momentum, sense)
        exits[str(int(Z))] = {"tau": float(np.max(np.abs(res.time - te))),
                              "r": float(np.max(np.linalg.norm(res.position - re, axis=1))),
                              "offset_max": float(np.max(np.abs(th))), "offset_min": float(np.min(th)),
                              "offsets_deg": [float(v) for v in np.degrees(th)]}
    te = tp + np.array([-15.0, -5.0, 5.0, 15.0])
    re, fin = _nondipole_forward(pulse, 0.0, Ip, te, np.zeros((4, 3)),
                                 np.array([vector_potential_from_field(pulse, [x], 0.0)[0] for x in te]))
    res = backpropagate(fin[:, :3], fin[:, 3:6], pulse.tau + 40.0, pulse, t_stop=0.0, charge=0.0, rtol=1e-11, atol=1e-13,
                        vector_potential_final=fin[:, 6:9])
    a = attoclock_analysis(res, fin[:, 3:6], pulse, t_start=0.0, t_end=pulse.tau, omega=0.057, bins=8)
    chk["exits"] = {"worst": max(exits["0"]["tau"], exits["0"]["r"], exits["1"]["tau"], exits["1"]["r"]), "charges": exits,
                    "pulse": "PolarizedPulse(0.0755, 0.057, 2, eps=1.0)"}
    chk["coulomb_free"] = {"offset": exits["0"]["offset_max"], "delay": float(a["delay"]),
                           "tau_fit_delay": float(a["tau_fit_delay"])}
    print(f"attoclock: exits within {chk['exits']['worst']:.1e} a.u.; Coulomb offsets "
          f"{min(exits['1']['offsets_deg']):.2f}-{max(exits['1']['offsets_deg']):.2f} deg; Coulomb-free offset "
          f"{chk['coulomb_free']['offset']:.1e} rad, delay {chk['coulomb_free']['delay']:.1e} a.u.", flush=True)
    out["checks"] = chk
    # figure: the longitudinal maxima of the exponent against gamma (c = 1e6, no prefactor) and the closed forms
    cf, F = 1e6, 0.05
    gam_pts = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5]
    pts = {"ring": [], "joint": [], "linear": []}
    for gm in gam_pts:
        w = gm * F / kappa
        A = F / w
        pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
        pz = longitudinal_peak(pul, [A, 0.0], Ip, c=cf, prefactor=False)
        pts["ring"].append((cf * pz - A * A / 2) / (Ip / 3))
        dp = distribution_peak(pul, 0.3, Ip, c=cf, prefactor=False)
        pts["joint"].append((cf * dp["pz"] - A * A / 2) / (Ip / 3))
        lin = PlaneWavePulse.monochromatic(A, w, cep=-math.pi / 2)
        pz = longitudinal_peak(lin, [0.0, 0.0], Ip, c=cf, prefactor=False, window=(-0.5 * math.pi / w, 0.5 * math.pi / w))
        pts["linear"].append(cf * pz / (Ip / 3))
    closed = [_nondipole_closed_forms(gm) for gm in gam_pts]
    fdev = {k: max(abs(v - cl[i]) for v, cl in zip(pts[k], closed)) for i, k in enumerate(("ring", "joint", "linear"))}
    g_line = [float(v) for v in np.linspace(0.01, 1.55, 155)]
    lines = [_nondipole_closed_forms(gm) for gm in g_line]
    ident = max(abs(_nondipole_closed_forms(gm)[0] - _nondipole_closed_forms(gm / 2)[2]) for gm in g_line)
    out["figure"] = {"gamma": gam_pts, "ring": pts["ring"], "joint": pts["joint"], "linear": pts["linear"],
                     "gamma_line": g_line, "ring_line": [v[0] for v in lines], "joint_line": [v[1] for v in lines],
                     "linear_line": [v[2] for v in lines], "c": cf, "field": F, "Ip": Ip, "gamma_max": max(gam_pts),
                     "max_deviation": max(fdev.values()), "deviations": fdev, "ring_equals_linear_at_half_gamma": ident}
    print(f"figure: module against the closed forms up to gamma = {max(gam_pts)}: " +
          ", ".join(f"{k} {v:.1e}" for k, v in fdev.items()) + f"; ring(gamma) - linear(gamma/2) {ident:.1e}", flush=True)
    # neon in circular 800 nm light: the light-front offset (<p_z> - <E>/c)/(I_p/c) against Chelkowski et al.'s 0.3
    Ipn = 21.5645 / AU_EV
    kn = math.sqrt(2 * Ipn)
    wn = _w(800.0)
    rows = []
    for inten in (2e14, 5e14, 1e15):
        E0 = _E0(inten)
        Fn = E0 / math.sqrt(2)
        An = Fn / wn
        pn = PlaneWavePulse.monochromatic(E0 / wn, wn, ellipticity=1.0)
        coh = radiation_pressure_coherent(2 * wn**2 * An**2, Ipn, wn)
        for nu in (0.0, 1.0 / kn):
            m = _nondipole_moments(pn, An, Fn, Ipn, nu, 60)
            m2 = _nondipole_moments(pn, An, Fn, Ipn, nu, 80)
            pk = distribution_peak(pn, 0.0, Ipn, c=C_LIGHT, nu=nu)
            rows.append({"intensity_wcm2": inten, "gamma": kn * wn / Fn, "nu": nu,
                         "light_front": (m["pz"] - m["energy"] / C_LIGHT) / (Ipn / C_LIGHT),
                         "light_front_n80": (m2["pz"] - m2["energy"] / C_LIGHT) / (Ipn / C_LIGHT),
                         "mean_above_coherent": (m["pz"] - coh) / (Ipn / C_LIGHT),
                         "mean_p2_ratio": (m["p_perp2"] - An * An) / (2 * Ipn / 3),
                         "peak_above_coherent": (pk["pz"] - coh) / (Ipn / C_LIGHT),
                         "peak_p2_ratio": (pk["p_perp"] ** 2 - An * An) / (2 * Ipn / 3)})
            print(f"neon {inten:.0e} W/cm^2 (gamma {kn * wn / Fn:.2f}), nu = {nu:.3f}: (<p_z> - <E>/c)/(I_p/c) = "
                  f"{rows[-1]['light_front']:.4f}; <p_z> above the coherent law {rows[-1]['mean_above_coherent']:.4f} I_p/c; "
                  f"maximum above it {rows[-1]['peak_above_coherent']:.4f} I_p/c", flush=True)
    out["neon"] = {"Ip": Ipn, "omega": wn, "wavelength_nm": 800.0, "c": C_LIGHT, "rows": rows, "chelkowski_fit": 0.3,
                   "grid_change": max(abs(r["light_front"] - r["light_front_n80"]) for r in rows)}
    return out


# ------------------------------------------------------------------------------------ sampling
def _sampling_special():
    """scipy's special functions, imported apart from the library (one import block per function)."""
    from scipy.special import erfcinv, erfinv, gammainc, gammaincc, gammaln
    return erfcinv, erfinv, gammainc, gammaincc, gammaln


def _sampling_variance(edges, sizes, p, a, th) -> tuple:
    """(variance, per-stratum terms) of the stratified estimate of <I^p> under Gamma(a, th) (as the record's helper)."""
    _, _, gammainc, gammaincc, gammaln = _sampling_special()
    e = np.asarray(edges, float)

    def seg(k):
        c = np.exp(k * np.log(th) + gammaln(a + k) - gammaln(a))
        lo, hi = e[:-1] / th, e[1:] / th
        return c * np.where(lo > a + k, gammaincc(a + k, lo) - gammaincc(a + k, hi), gammainc(a + k, hi) - gammainc(a + k, lo))
    W, m1, m2 = seg(0.0), seg(float(p)), seg(2.0 * p)
    Wp = np.maximum(W, 1e-300)
    terms = W**2 * np.maximum(m2 / Wp - (m1 / Wp) ** 2, 0.0) / np.asarray(sizes, float)
    return float(terms.sum()), terms


def _sampling_cell_rows() -> list:
    """Cell drive-gamma-law, as the record computes it (n = 4000, seed 600 + M, p = 2, 3, 4, M = 1, 2, 4)."""
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.drivers.sampling import estimate, sample_drive
    from ultrafastq.ensembles.estimators import GammaIntensityLaw
    rows = []
    ps = np.array([2.0, 3.0, 4.0])
    for M in (1, 2, 4):
        s = sample_drive(BSVDriver(M), "temporal-mode", 4000, method="log-strata", rng=600 + M)
        e = estimate(s, s.intensities[:, None] ** ps[None, :])
        exact = np.asarray(GammaIntensityLaw(1.0, float(M)).moment(ps), float)
        for i, p in enumerate(ps):
            rows.append({"M": M, "p": float(p), "estimate": float(e.value[i]), "se": float(e.standard_error[i]),
                         "exact": float(exact[i]), "z": float((e.value[i] - exact[i]) / e.standard_error[i])})
    return rows


def part_sampling() -> dict:
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.drivers.sampling import estimate, normal_order_moment, sample_drive
    from ultrafastq.phasespace import coherent, displaced_squeezed, squeezed_vacuum, squeezing_for_nbar, thermal
    erfcinv, erfinv, _, _, gammaln = _sampling_special()
    out: dict = {}
    states = (coherent(1.2 + 0.5j), thermal(2.0), squeezed_vacuum(squeezing_for_nbar(3.0)), displaced_squeezed(0.8 - 0.4j, 0.6, 1.1))
    reps = (("wigner", "minimal"), ("husimi", "minimal"), ("positive-p", "minimal"), ("positive-p", "canonical"))
    worst, n_cmp = 0.0, 0
    for st in states:
        for rep, gauge in ((("P", "minimal"),) if st.is_positive("P") else ()) + reps:
            s = sample_drive(st, rep, 6, method="quadrature", gauge=gauge)
            for p, q in ((1, 1), (0, 2), (1, 2), (2, 2), (3, 3)):
                ref = complex(st.normal_moment(p, q))
                worst = max(worst, abs(complex(normal_order_moment(s, p, q).value) - ref) / max(1.0, abs(ref)))
                n_cmp += 1
    out["orderings"] = {"worst_relative": float(worst), "comparisons": n_cmp, "nodes_per_direction": 6, "highest_order": 3}
    print(f"orderings: largest relative difference {worst:.1e} over {n_cmp} comparisons", flush=True)
    # the k = 1/2 law at n = 400: runs of the three designs and the closed forms
    a, th, n, R, H = 0.5, 2.0, 400, 300, 200
    ps = np.array([1.0, 2.0, 4.0, 6.0])
    exact = np.exp(ps * np.log(th) + gammaln(a + ps) - gammaln(a))
    seeds = {"log-strata": 0, "plain": 10_000, "stratified": 20_000}
    runs: dict = {m: [] for m in seeds}
    se2 = []
    for k in range(R):
        for method, base in seeds.items():
            s = sample_drive(BSVDriver(1), "temporal-mode", n, method=method, rng=base + k)
            e = estimate(s, s.intensities[:, None] ** ps[None, :])
            runs[method].append(e.value)
            if method == "log-strata":
                se2.append(e.standard_error ** 2)
                edges_log, sizes_log = s.meta["strata_edges"], np.bincount(s.strata)
    runs = {m: np.array(v) for m, v in runs.items()}
    se2 = np.array(se2)
    u = np.arange(1, H) / H
    edges_cdf = np.concatenate([[0.0], np.where(u < 0.5, 2 * erfinv(u) ** 2, 2 * erfcinv(1 - u) ** 2), [np.inf]])
    sizes_cdf = np.full(H, 2)
    rows = []
    for i, p in enumerate(ps):
        v_log, terms = _sampling_variance(edges_log, sizes_log, p, a, th)
        v_cdf, _ = _sampling_variance(edges_cdf, sizes_cdf, p, a, th)
        v_plain = float((np.exp(2 * p * np.log(th) + gammaln(a + 2 * p) - gammaln(a)) - exact[i] ** 2) / n)
        lg = runs["log-strata"][:, i]
        rows.append({"p": float(p), "exact": float(exact[i]), "variance_log": v_log, "variance_cdf": v_cdf, "variance_plain": v_plain,
                     "gain_log": v_plain / v_log, "gain_cdf": v_plain / v_cdf, "h_eff": float(terms.sum() ** 2 / np.sum(terms**2)),
                     "bias_log_z": float((lg.mean() - exact[i]) / (lg.std(ddof=1) / np.sqrt(R))),
                     "variance_over_closed_form": float(lg.var(ddof=1) / v_log), "se2_over_closed_form": float(se2[:, i].mean() / v_log),
                     "plain_variance_over_closed_form": float(runs["plain"][:, i].var(ddof=1) / v_plain),
                     "cdf_variance_over_closed_form": float(runs["stratified"][:, i].var(ddof=1) / v_cdf),
                     "runs_relative_sd": {m: float(runs[m][:, i].std(ddof=1) / exact[i]) for m in seeds}})
        print(f"k = 1/2, p = {p:g}: gain {v_plain / v_log:.3g} (equal-probability strata {v_plain / v_cdf:.3g}); runs over the closed "
              f"form {rows[-1]['variance_over_closed_form']:.3f}, <SE^2> {rows[-1]['se2_over_closed_form']:.3f}", flush=True)
    out["k_half"] = {"n": n, "runs": R, "strata": H, "rows": rows, "log_strata_tails": [1.0 / H, 1e-12]}
    pg = np.round(np.arange(0.5, 8.0 + 1e-9, 0.25), 2)
    curves: dict = {"plain": [], "cdf": [], "log": []}
    for p in pg:
        m1 = float(np.exp(p * np.log(th) + gammaln(a + p) - gammaln(a)))
        v_plain = float((np.exp(2 * p * np.log(th) + gammaln(a + 2 * p) - gammaln(a)) - m1**2) / n)
        curves["plain"].append(float(np.sqrt(v_plain) / m1))
        curves["cdf"].append(float(np.sqrt(_sampling_variance(edges_cdf, sizes_cdf, p, a, th)[0]) / m1))
        curves["log"].append(float(np.sqrt(_sampling_variance(edges_log, sizes_log, p, a, th)[0]) / m1))
    # a tail-dominated moment
    sv = states[2]
    ex = float(sv.normal_moment(4, 4).real)
    tail: dict = {"n": 2000, "runs": 100, "exact": ex}
    for method in ("log-strata", "stratified"):
        vals, ses = [], []
        for k in range(100):
            e = normal_order_moment(sample_drive(sv, "wigner", 2000, method=method, rng=500 + k), 4, 4)
            vals.append(float(e.value.real))
            ses.append(float(e.standard_error))
        vals, ses = np.array(vals), np.array(ses)
        tail[method] = {"coverage": float(np.mean(np.abs(vals - ex) <= 2 * ses)), "bias_z": float((vals.mean() - ex) / (vals.std(ddof=1) / 10)),
                        "relative_spread": float(vals.std(ddof=1) / ex), "median_se_over_spread": float(np.median(ses) / vals.std(ddof=1))}
        print(f"tail moment, {method}: coverage {tail[method]['coverage']:.2f}, median SE over spread "
              f"{tail[method]['median_se_over_spread']:.2f}, bias {tail[method]['bias_z']:+.2f} sd/sqrt(R)", flush=True)
    out["tail"] = tail
    # the control variate
    fp, fc = [], []
    for k in range(400):
        s = sample_drive(BSVDriver(1), "temporal-mode", 200, rng=k)
        c = s.points[:, 0].real
        fp.append(float(estimate(s, c**2).value))
        fc.append(float(estimate(s, c**2, control=(np.abs(c), np.sqrt(2 / np.pi))).value))
    out["control"] = {"n": 200, "runs": 400, "ratio": float(np.var(fc, ddof=1) / np.var(fp, ddof=1)), "target": float(1 - 1 / (np.pi - 2))}
    print(f"control variate: variance ratio {out['control']['ratio']:.4f} (1 - rho^2 = {out['control']['target']:.4f})", flush=True)
    # the bootstrap
    boot = {}
    for i, method in enumerate(("plain", "stratified", "log-strata", "importance")):
        s = sample_drive(sv, "husimi", 400, method=method, rng=70 + i)
        f = np.abs(s.points[:, 0]) ** 2
        boot[method] = float(estimate(s, f, n_boot=2000, rng=1).standard_error / estimate(s, f).standard_error)
    out["bootstrap"] = {"ratios": boot, "worst": float(max(abs(v - 1) for v in boot.values())), "n_boot": 2000}
    print("bootstrap over analytic error: " + ", ".join(f"{m} {v:.4f}" for m, v in boot.items()), flush=True)
    # cell drive-gamma-law
    cell = _sampling_cell_rows()
    out["cell"] = {"rows": cell, "max_z": float(max(abs(x["z"]) for x in cell)), "tolerance": 4.0, "n": 4000,
                   "largest_relative_se": float(max(x["se"] / x["exact"] for x in cell))}
    print(f"cell drive-gamma-law: largest |deviation| {out['cell']['max_z']:.2f} SE (tolerance 4)", flush=True)
    out["figure"] = {"n": n, "runs": R, "p": [float(x) for x in pg], "plain": curves["plain"], "cdf": curves["cdf"],
                     "log": curves["log"], "p_runs": [float(x) for x in ps],
                     "runs_plain": [r["runs_relative_sd"]["plain"] for r in rows],
                     "runs_cdf": [r["runs_relative_sd"]["stratified"] for r in rows],
                     "runs_log": [r["runs_relative_sd"]["log-strata"] for r in rows]}
    return out


# ------------------------------------------------------------------------------ response_table
def _response_table_roundoff_part(t, x, Om, t_c, power):
    return np.finfo(float).eps * (1 + Om * np.max(np.abs(t - t_c))) * Om**power * (t[1] - t[0]) * np.sum(np.abs(x))


def _response_table_part_checks() -> dict:
    """The five live checks of engines_response_table at their settings: the numbers of the SM paragraph."""
    from ultrafastq.ensembles.core import focal_volume
    from ultrafastq.media.response_table import ResponseTable, focal_average, interpolation_error, sfa_response
    from ultrafastq.propagation.harmonic_rz import _band_yields
    from ultrafastq.propagation.macroscopic_bsv import single_atom_grid
    from ultrafastq.semiclassical.sfa import sfa_dipole_response
    Ip, w = 0.5792, 45.563352529 / 800.0
    orders = np.arange(11.0, 40.0, 2.0)
    fast = sfa_response(Ip, 4, pts_per_cycle=128)
    t_c = 0.5 * 4 * 2 * np.pi / w
    r = sfa_dipole_response(np.sqrt(2e14 / 3.50944758e16), w, Ip, n_cycles=4, pts_per_cycle=128, depletion=True,
                            cep=0.7 - w * t_c)
    axis, vals, _ = fast(2e14, 0.7, 800.0)
    t, x = np.asarray(r["t"]), np.asarray(r["dipole"]) * np.hanning(len(r["t"]))
    integer = np.abs(axis - np.rint(axis)) < 1e-9
    h = np.asarray(r["harmonics"])
    k = np.searchsorted(h, axis[~integer])
    e1 = float(np.max(np.abs(vals[~integer] - np.conj(np.asarray(r["amplitude"])[k]) * np.exp(-1j * h[k] * w * t_c))
                      / _response_table_roundoff_part(t, x, h[k] * w, t_c, 2)))
    q = axis[integer]
    X = np.fft.rfft(x, 8 * (t.size - 1) // 4) * (t[1] - t[0])
    pad = -(q * w) ** 2 * np.conj(X[(8 * q).astype(int)]) * np.exp(-1j * q * w * t_c)
    e2 = float(np.max(np.abs(vals[integer] - pad) / _response_table_roundoff_part(t, x, q * w, t_c, 2)))
    tab = ResponseTable.build(fast, np.geomspace(1e14, 3e14, 3), np.linspace(0, 2 * np.pi, 4, endpoint=False),
                              (790.0, 810.0), orders)
    I, C, L = tab.intensities, tab.ceps, tab.wavelengths
    ii, jj, kk = (g.ravel() for g in np.meshgrid(np.arange(I.size), np.arange(C.size), np.arange(L.size), indexing="ij"))
    scale = np.abs(tab.D).reshape(tab.D.shape[0], -1).max(axis=1)
    nodes_err = {m: float(np.max(np.abs(tab(I[ii], C[jj], L[kk], mode=m) - tab.D[:, ii, jj, kk].T) / scale))
                 for m in ("logphase", "complex")}
    anti = float(np.max(np.abs(tab.D[:, :, 2:] + tab.D[:, :, :2])) / np.max(np.abs(tab.D)))
    short = sfa_response(Ip, 4, pts_per_cycle=128, trajectories="short")
    so = np.arange(13.0, 36.0, 2.0)
    ts = ResponseTable.build(short, np.geomspace(1e14, 3e14, 17), orders=so)
    mid = np.sqrt(ts.intensities[1:] * ts.intensities[:-1])
    direct = ResponseTable.build(short, mid, orders=so).D[:, :, 0, 0].T
    err = interpolation_error(ts)
    ratio = np.abs(ts(mid) - direct) / ts.error_at(err, mid)
    fa = focal_average(ts, 3e14, "thin", 6, i_min_fraction=1.0 / 3.0, error=err, response=short)
    rf = float(np.max(np.abs(fa["yield"] - fa["direct"]) / fa["error"]))
    fnodes = np.array([m["intensity"] for m in focal_volume(6, peak=3e14, geometry="thin", i_min_fraction=1.0 / 3.0).members])
    tn = ResponseTable.build(fast, fnodes, orders=orders)
    fn = focal_average(tn, 3e14, "thin", 6, i_min_fraction=1.0 / 3.0)
    at_nodes = float(np.max(np.abs(fn["yield"] / np.einsum("k,qk->q", fn["weights"], np.abs(tn.D[:, :, 0, 0]) ** 2) - 1)))
    grid = single_atom_grid(np.geomspace(1e14, 3e14, 3), Ip=Ip, omega=0.057, n_cycles=2, pts_per_cycle=64)
    tg = ResponseTable.from_grid(grid)
    back = tg.to_grid()
    same = list(back) == list(grid) and all(
        (back[k2].tobytes() == v.tobytes()) if isinstance(v, np.ndarray) else back[k2] == v for k2, v in grid.items())
    qb = np.arange(11, 21, 2)
    B = _band_yields(grid, qb)
    eb = float(np.max(np.abs(np.abs(tg.D[np.searchsorted(tg.orders, qb), :, 0, 0].T) ** 2 - B) / B.max()))
    c = {"exact_samples": e1, "exact_orders": e2, "nodes_logphase": nodes_err["logphase"],
         "nodes_complex": nodes_err["complex"], "antiperiodic": anti, "held_out_max": float(np.max(ratio)),
         "held_out_median": float(np.median(ratio)), "held_out_nodes": int(ts.intensities.size),
         "focal_at_nodes": at_nodes, "focal_between": rf, "grid_round_trip": bool(same), "band_yields": eb}
    print(f"checks: exact {max(e1, e2):.3f} of the round-off bound; nodes {max(nodes_err.values()):.1e}; antiperiodic "
          f"{anti:.1e}; held-out {c['held_out_max']:.3f} (median {c['held_out_median']:.3f}); focal {at_nodes:.1e} and "
          f"{rf:.3f}; grid round trip {same}, band yields {eb:.1e}", flush=True)
    return c


def _response_table_part_thin_target() -> dict:
    """Cell response-table-thin-target: the single-atom grid of consistency.thin_jet_rz (argon, ppt_p, 8 cycles, 200
    samples per cycle, 60 intensities 1e13-1e15 W/cm^2), its thin-target focal integral at 2e14 W/cm^2 (384 shells down
    to 1e-4 of the peak, band-integrated H15-H45) against the focal average of ResponseTable.from_grid of the same grid,
    linear in ln I as the thin-target model (the criterion) and cubic (for comparison)."""
    from ultrafastq.media.response_table import ResponseTable, focal_average, interpolation_error
    from ultrafastq.propagation.macroscopic_bsv import macroscopic_spectrum, single_atom_grid
    s = {"Ip": 0.5792, "omega": 0.057, "n_cycles": 8.0, "pts_per_cycle": 200, "rate_model": "ppt_p", "peak": 2e14,
         "focal_nodes": 384, "i_min_fraction": 1e-4, "intensity_kind": "linear", "n_intensities": 60,
         "I_lo": 1e13, "I_hi": 1e15}
    orders = np.arange(15.0, 46.0, 2.0)
    I = np.geomspace(s["I_lo"], s["I_hi"], s["n_intensities"])
    grid = single_atom_grid(I, Ip=s["Ip"], omega=s["omega"], n_cycles=s["n_cycles"], pts_per_cycle=s["pts_per_cycle"],
                            rate_model=s["rate_model"])
    ref = macroscopic_spectrum(grid, s["peak"], n_modes=0, focal=True, phase_matching=False, focal_nodes=s["focal_nodes"],
                               i_min_fraction=s["i_min_fraction"])
    h = ref["harmonics"]
    y_ref = np.array([np.trapezoid(ref["spectrum"][(h >= qq - 0.5) & (h < qq + 0.5)], h[(h >= qq - 0.5) & (h < qq + 0.5)])
                      for qq in orders])
    tab = ResponseTable.from_grid(grid, orders=orders, value="band")
    rows = {}
    for kind in ("linear", "cubic"):
        err = interpolation_error(tab, intensity_kind=kind)
        fa = focal_average(tab, s["peak"], "thin", s["focal_nodes"], i_min_fraction=s["i_min_fraction"], error=err,
                           intensity_kind=kind)
        rel = fa["yield"] / y_ref - 1
        est = fa["error"] / fa["yield"]
        rows[kind] = {"Y_table": fa["yield"].tolist(), "error": fa["error"].tolist(), "rel": rel.tolist(),
                      "estimate": est.tolist(), "ratio": (np.abs(rel) / est).tolist(),
                      "median_relative_loo": float(np.median(err["relative"])), "below_fraction": fa["below_fraction"]}
    lin, cub = rows["linear"], rows["cubic"]
    diff = float(max(lin["ratio"]))
    both = float(max(abs(a) / (b + c) for a, b, c in zip(cub["rel"], cub["estimate"], lin["estimate"])))
    print(f"thin target: linear |Y_t/Y_r - 1| up to {max(abs(v) for v in lin['rel']):.3f}, largest over the estimate "
          f"{diff:.3f}; cubic up to {max(abs(v) for v in cub['rel']):.3f} (over its own estimate "
          f"{max(cub['ratio']):.2f}, over both estimates {both:.3f}); below the grid {lin['below_fraction']:.3f}", flush=True)
    return {"settings": s, "orders": orders.tolist(), "intensities": I.tolist(),
            "band_amplitudes": np.real(tab.D[:, :, 0, 0]).tolist(), "Y_ref": y_ref.tolist(), "linear": lin, "cubic": cub,
            "difference": diff, "tolerance": 1.0, "cubic_over_both_estimates": both, "regression_index": 30}


def _response_table_part_sfa_direct() -> dict:
    """Cell response-table-sfa-direct: argon's short orbits (8 cycles, 220 samples per cycle, 800 nm, ppt_p) on 77
    log-spaced intensities from 1e13 to 4e14 W/cm^2, H11-H41; thin-target focal averages (32 shells from 0.1 of the
    peak) at peaks 1e14, 2e14 and 4e14 W/cm^2 from the table and directly from the SFA at the same nodes."""
    from ultrafastq.media.response_table import ResponseTable, focal_average, interpolation_error, sfa_response
    s = {"Ip": 0.5792, "n_cycles": 8.0, "pts_per_cycle": 220, "rate_model": "ppt_p", "trajectories": "short",
         "wavelength_nm": 800.0, "n_intensities": 77, "I_lo": 1e13, "I_hi": 4e14, "peaks": [1e14, 2e14, 4e14],
         "focal_nodes": 32, "i_min_fraction": 0.1}
    resp = sfa_response(s["Ip"], s["n_cycles"], pts_per_cycle=s["pts_per_cycle"], rate_model=s["rate_model"],
                        trajectories=s["trajectories"])
    orders = np.arange(11.0, 42.0, 2.0)
    I = np.geomspace(s["I_lo"], s["I_hi"], s["n_intensities"])
    tab = ResponseTable.build(resp, I, orders=orders)
    err = interpolation_error(tab)
    print(f"sfa direct: table of {I.size} nodes; median relative leave-one-out {float(np.median(err['relative'])):.4f}",
          flush=True)
    rows, y_direct, reg = [], [], None
    for peak in s["peaks"]:
        fa = focal_average(tab, peak, "thin", s["focal_nodes"], i_min_fraction=s["i_min_fraction"], error=err,
                           response=resp)
        ratio = np.abs(fa["yield"] - fa["direct"]) / fa["error"]
        rel = fa["yield"] / fa["direct"] - 1
        rows.append({"peak": peak, "Y": fa["yield"].tolist(), "Y_err": fa["error"].tolist(), "Y_direct": fa["direct"].tolist(),
                     "ratio": ratio.tolist(), "rel": rel.tolist(), "below_fraction": fa["below_fraction"]})
        y_direct.append(fa["direct"].tolist())
        if peak == 2e14:
            j = s["focal_nodes"] // 2
            reg = {"intensity": float(fa["intensities"][j]), "D_re": np.real(fa["direct_amplitudes"][j]).tolist(),
                   "D_im": np.imag(fa["direct_amplitudes"][j]).tolist()}
        print(f"sfa direct at {peak:.0e} W/cm^2: |Y - Y_direct| up to {float(np.max(ratio)):.3f} of the bound, "
              f"|Y/Y_direct - 1| up to {float(np.max(np.abs(rel))):.4f}", flush=True)
    diff = float(max(max(r["ratio"]) for r in rows))
    return {"settings": s, "orders": orders.tolist(), "intensities": I.tolist(), "D_re": np.real(tab.D[:, :, 0, 0]).tolist(),
            "D_im": np.imag(tab.D[:, :, 0, 0]).tolist(), "Y_direct": y_direct, "rows": rows, "regression": reg,
            "difference": diff, "tolerance": 1.0, "largest_relative": float(max(max(abs(v) for v in r["rel"]) for r in rows)),
            "median_relative_loo": float(np.median(err["relative"]))}


def _response_table_part_harmonic_rz() -> dict:
    """harmonic_rz.macroscopic_hhg with a table (argon's SFA, 8 cycles, 200 samples per cycle, ppt_p; 24 intensities
    1e13-2.5e14 W/cm^2, H15-H41): a thin jet (20 um at 1 mbar, w0 = 50 um, 2e14 W/cm^2) radiates the focal integral."""
    from ultrafastq.media.response_table import ResponseTable, sfa_response
    from ultrafastq.propagation.harmonic_rz import macroscopic_hhg
    resp = sfa_response(0.5792, 8, pts_per_cycle=200, rate_model="ppt_p")
    orders = np.arange(15, 42, 2)
    tab = ResponseTable.build(resp, np.geomspace(1e13, 2.5e14, 24), orders=orders.astype(float), keep_spectra=True)
    grid = tab.to_grid()
    kw = dict(I_peak_wcm2=2e14, w0=50e-6, jet_length=20e-6, pressure_bar=0.001, n_z=30, n_r=96, orders=orders)
    a = macroscopic_hhg(grid, table=tab, **kw)
    b = macroscopic_hhg(grid, **kw)
    pt = float(np.max(np.abs(a["yield"] / a["thin_limit"] - 1)))
    pd = float(np.max(np.abs(b["yield"] / b["thin_limit"] - 1)))
    print(f"harmonic_rz: thin jet with the table {pt:.1e} from Parseval, the default path {pd:.1e}", flush=True)
    return {"parseval_table": pt, "parseval_default": pd, "orders": orders.tolist(),
            "table_over_band_thin_limit": (np.asarray(a["thin_limit"]) / np.asarray(b["thin_limit"])).tolist()}


def part_response_table() -> dict:
    out = {"checks": _response_table_part_checks(), "thin_target": _response_table_part_thin_target()}
    out["harmonic_rz"] = _response_table_part_harmonic_rz()
    out["sfa_direct"] = _response_table_part_sfa_direct()
    tt = out["thin_target"]
    out["figure"] = {"orders": tt["orders"], "rel_linear": tt["linear"]["rel"], "estimate_linear": tt["linear"]["estimate"],
                     "rel_cubic": tt["cubic"]["rel"], "peak": tt["settings"]["peak"], "focal_nodes": tt["settings"]["focal_nodes"]}
    return out


# ---------------------------------------------------------------------------- sources_protocol
def _sources_protocol_slim(r: dict) -> dict:
    """A protocol check without its criteria (the values, verdicts and details only)."""
    return {"passed": r["passed"], "failed": r["failed"], "order": r.get("order"), "export": r.get("export"),
            "n_times": r.get("n_times"), "n_modes": r.get("n_modes"), "engine": r.get("engine"), "example": r.get("example"),
            "checks": {k: {"passed": v["passed"], "value": v["value"], "required": v["required"], "detail": v["detail"]}
                       for k, v in r["checks"].items()}}


def part_sources_protocol() -> dict:
    from ultrafastq.modes import harmonic_spec
    from ultrafastq.qhhg.hierarchy import OBSERVABLES
    from ultrafastq.sources import SOURCES, KernelSource
    from ultrafastq.sources.collective import CollectiveSource
    from ultrafastq.sources.protocol import (
        ATOMIC_TOLERANCES,
        TWO_LEVEL_TOLERANCES,
        atomic_route_agreement,
        check_source,
        example_source,
        protocol_report,
        route_table_for_source,
        two_level_route_agreement,
    )
    out: dict = {}
    t0 = time.time()
    names = sorted(SOURCES)
    inst = {n: example_source(n) for n in names}
    rep = protocol_report(names, sources=inst)
    out["report"] = {n: _sources_protocol_slim(r) for n, r in rep["sources"].items()}
    out["all_passed"], out["n_sources"] = bool(rep["all_passed"]), int(rep["n_sources"])
    ident = ("mean", "kernel_export", "kernel_hermitian", "contraction_homogeneity", "third_order")
    out["worst"] = {c: max(float(r["checks"][c]["value"] or 0.0) for r in rep["sources"].values() if c in r["checks"])
                    for c in ident}
    out["worst"]["psd"] = min(float(r["checks"]["kernel_positive_semidefinite"]["value"]) for r in rep["sources"].values())
    out["worst"]["nyquist"] = max(float(r["checks"]["time_grid"]["value"]) for r in rep["sources"].values())
    out["worst"]["regime"] = max(float(r["checks"]["in_declared_regime"]["value"] or 0.0) for r in rep["sources"].values())
    out["worst"]["gaussian"] = min(float(r["checks"]["gaussian_state_physical"]["value"]) for r in rep["sources"].values())
    out["off_diagonal_two_level"] = rep["sources"]["two_level"]["checks"]["three_point_off_diagonal"]["value"]
    print(f"protocol: {sum(r['passed'] for r in rep['sources'].values())} of {len(names)} pass; worst identity "
          f"{max(out['worst'][c] for c in ident):.1e}, psd {out['worst']['psd']:.1e}; {time.time() - t0:.0f} s", flush=True)
    base = example_source("two_level", pts_per_cycle=40)
    cases = {"collective": (CollectiveSource(base, 2, 0.2), ["exact_joint"]),
             "plain_order_3": (KernelSource(base.d_mean, base.kernel, base.t, base.modes, base.coupling, "plain3",
                                            base.three_point), ["third_order"]),
             "negative_kernel": (KernelSource(base.d_mean, -base.kernel, base.t, base.modes, base.coupling, "negative"),
                                 ["kernel_positive_semidefinite"]),
             "above_nyquist": (KernelSource(base.d_mean, base.kernel, base.t, harmonic_spec(1.0, [25]), base.coupling, "fast"),
                               ["time_grid"])}
    ref = {}
    for name, (s, expect) in cases.items():
        r = check_source(s, run_exact_joint=False)
        ref[name] = {"failed": r["failed"], "expected": expect, "refused": bool(not r["passed"] and set(expect) <= set(r["failed"]))}
    out["refusals"] = {"cases": ref, "control_passes": bool(check_source(base, run_exact_joint=False)["passed"]),
                       "n_refused": sum(1 for v in ref.values() if v["refused"]), "n_cases": len(ref)}
    variants = {n: inst[n] for n in names}
    variants["hubbard_closed_shell"] = example_source("hubbard", U=0.0)
    variants["intraband_cold"] = example_source("intraband", thermal_spread=0.0)
    chooser = {}
    for name, s in variants.items():
        table = route_table_for_source(s)
        tr = table["traced_spectrum"]
        chooser[name] = {"recommended": {o: table[o]["recommended"] for o in OBSERVABLES},
                         "applicable": {o: table[o]["applicable"] for o in OBSERVABLES}, "flags": tr["flags"],
                         "connected_share": tr["evidence"]["connected_share"], "deficit": tr["evidence"]["deficit"],
                         "route_recommendation_pick": {o: table[o]["route_recommendation"]["recommended"] for o in OBSERVABLES}}
    out["chooser"] = chooser
    print("chooser, traced spectrum: " + ", ".join(f"{n} {c['recommended']['traced_spectrum']}" for n, c in chooser.items()),
          flush=True)
    a = atomic_route_agreement()
    out["atomic"] = a
    out["atomic_tolerances"] = dict(ATOMIC_TOLERANCES)
    print(f"atom: coherent kernel-classical {a['deviations']['coherent_kernel_vs_classical']:.1e}, photons kernel-exact "
          f"{a['deviations']['photons_kernel_vs_exact']:.1e}, amplitudes {a['deviations']['coherent_kernel_vs_exact']:.1e}; "
          f"connected share {a['information']['connected_share']}; {time.time() - t0:.0f} s", flush=True)
    t2 = two_level_route_agreement(source=inst["two_level"])
    half = two_level_route_agreement(g=0.00125)
    out["two_level"], out["two_level_half"] = t2, half
    out["two_level_tolerances"] = dict(TWO_LEVEL_TOLERANCES)
    out["two_level_ratio"] = {k: float(t2["grouped"][k] / half["grouped"][k])
                              for k in ("moments_kernel_vs_exact", "third_kernel_vs_exact", "squeezing_kernel_vs_exact")}
    out["two_level_ratio_each"] = {k: float(t2["deviations"][k] / half["deviations"][k]) for k in t2["deviations"]}
    print(f"two-level: moments {t2['grouped']['moments_kernel_vs_exact']:.1e}, third {t2['grouped']['third_kernel_vs_exact']:.1e}, "
          f"regression {t2['grouped']['regression_vs_kernel']:.1e}; halving g: {out['two_level_ratio']}; "
          f"{time.time() - t0:.0f} s", flush=True)
    out["figure"] = {}
    return out


# ---------------------------------------------------------------------------------------- uppe
def _uppe_bessel01(x):
    """J0(x) and J1(x) from their power series (|x| < 1: twelve terms are exact to round-off)."""
    j0 = sum((-1) ** k * (x / 2) ** (2 * k) / math.factorial(k) ** 2 for k in range(12))
    j1 = sum((-1) ** k * (x / 2) ** (2 * k + 1) / (math.factorial(k) * math.factorial(k + 1)) for k in range(12))
    return j0, j1


def _uppe_inst_freq(uppe, E, t, band=None):
    """-d arg E_a / dt and |E_a| of a real field from its analytic field (spectral derivative)."""
    om = 2 * np.pi * np.fft.rfftfreq(t.size, t[1] - t[0])
    Ea = uppe.analytic_signal(E, t, band)
    dEa = uppe.analytic_signal(np.fft.irfft(np.fft.rfft(E) * (1j * om), n=t.size), t, band)
    a2 = np.abs(Ea) ** 2
    return -np.imag(np.conj(Ea) * dEa) / np.where(a2 > 0, a2, 1.0), np.abs(Ea)


def _uppe_peak(y):
    """The maximum of a sampled, locally Gaussian peak: the parabola through ln y at the largest sample."""
    i = int(np.argmax(y))
    lm, l0, lp = np.log(y[i - 1]), np.log(y[i]), np.log(y[i + 1])
    return float(np.exp(l0 - (lp - lm) ** 2 / (8 * (lp - 2 * l0 + lm))))


def _uppe_beam():
    """A Gaussian beam (w0 = 50 um, 800 nm, 10 fs) through +-2 z_R in vacuum: the on-axis amplitude of three frequencies
    of the pulse against the exact (non-paraxial) angular-spectrum integral and the paraxial q(z0)/q(z), the rms width
    against the paraxial w(z), and the energy."""
    from ultrafastq.propagation import uppe
    from ultrafastq.propagation.driver_rzt import C, Gas, radial_weights
    from ultrafastq.propagation.hankel import QDHT
    from ultrafastq.propagation.harmonic_rz import gaussian_driver
    lam, w0 = 800e-9, 50e-6
    k0, zR = 2 * np.pi / lam, np.pi * w0**2 / lam
    z0 = -2 * zR
    q = QDHT(64, 6 * w0 * np.sqrt(5))
    t = (np.arange(1024) - 512) * lam / C / 16
    A = 1e9 * gaussian_driver(q.r, z0, w0, 2 * zR)[:, None] * np.exp(-t**2 / (2 * (10e-15) ** 2))[None, :]
    zs = z0 + np.arange(5) * zR
    r = uppe.propagate_uppe(uppe.field_from_envelope(A, t, lam), t, q, zs, Gas(n2=0.0, rho_nt=0.0, plasma=False, losses=False),
                            species=None, kerr=False, record_fields=True)
    a = 1 / (w0**2 * (1 + 1j * z0 / zR))                      # the input profile exp(-a r^2) / (1 + i z0/zR)
    xg, wg = np.polynomial.legendre.leggauss(24)
    edges = np.linspace(0.0, 12 / (np.pi * w0), 301)
    nu = 0.5 * (edges[1:, None] - edges[:-1, None]) * (xg[None, :] + 1) + edges[:-1, None]
    ww = 0.5 * (edges[1:, None] - edges[:-1, None]) * wg[None, :]
    F = (np.pi / a) * np.exp(-np.pi**2 * nu**2 / a)
    om_all = 2 * np.pi * np.fft.rfftfreq(t.size, t[1] - t[0])
    wts = radial_weights(q)
    ex, par, wid, bound, gouy = 0.0, 0.0, 0.0, np.inf, (0.0, 0.0)
    for f in (0.97, 1.0, 1.03):                                  # within the pulse spectrum (1/T0 = 0.04 omega0)
        m = int(np.argmin(np.abs(r["omega"] - f * k0 * C)))
        k = float(r["omega"][m] / C)
        ratio = r["axis_amplitude"][:, m] / r["axis_amplitude"][0, m]
        exact = np.array([np.sum(ww * 2 * np.pi * F * np.exp(1j * (np.sqrt(k**2 - 4 * np.pi**2 * nu**2) - k) * dz) * nu)
                          for dz in zs - z0])
        qz0 = (k / k0) * (z0 - 1j * zR)                         # the profile is a Gaussian beam of q = (k/k0)(z - i zR)
        mt = int(np.argmin(np.abs(om_all - r["omega"][m])))
        prof = np.abs(np.array([np.fft.rfft(fl, axis=1)[:, mt] for fl in r["fields"]])) ** 2
        w_rms = np.sqrt(2 * np.sum(wts * q.r**2 * prof, axis=1) / np.sum(wts * prof, axis=1))
        w_par = np.sqrt(2 * np.abs(qz0 + zs - z0) ** 2 / (k * (k / k0) * zR))
        ex = max(ex, float(np.max(np.abs(ratio - exact / exact[0]))))
        par = max(par, float(np.max(np.abs(ratio - qz0 / (qz0 + zs - z0)))))
        wid = max(wid, float(np.max(np.abs(w_rms / w_par - 1))))
        bound = min(bound, 40 / (k * w0) ** 2)
        if f == 1.0:
            gouy = (float(np.angle(ratio[-1])), float(np.angle(qz0 / (qz0 + zs[-1] - z0))))
    return {"exact": ex, "paraxial": par, "width": wid, "bound": float(bound), "gouy_uppe": gouy[0], "gouy_paraxial": gouy[1],
            "energy": float(np.max(np.abs(r["energy"] / r["energy"][0] - 1))), "kw0": float(k0 * w0)}


def _uppe_dispersion():
    """A 6 fs pulse (field half-width at 1/e) through 10 cm of argon at 5 bar in the frame moving at c: the centroid delay,
    the time-frequency covariance and the variance growth against the closed-form Taylor coefficients of the Sellmeier
    index, with tolerances of ten times the first neglected terms."""
    from ultrafastq.propagation import uppe
    from ultrafastq.propagation.driver_rzt import C, Gas
    lam = 800e-9
    rho, L, T0 = 5 * uppe.BORZSONYI_DENSITY, 0.1, 6e-15
    t = (np.arange(8192) - 2048) * lam / C / 16
    E0 = 1e9 * np.exp(-t**2 / (2 * T0**2)) * np.cos(2 * np.pi * C / lam * t)
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], Gas(n2=0.0, rho_nt=rho, plasma=False, losses=False), species="Ar",
                            kerr=False, frame_velocity=C)
    k = uppe.dispersion_coefficients("Ar", rho, lam, order=7)["k"]
    W2, W4, W6 = 1 / (2 * T0**2), 3 / (4 * T0**4), 15 / (8 * T0**6)
    delay = (k[1] - 1 / C) * L + k[3] * L / 2 * W2 + k[5] * L / 24 * W4
    cov = k[2] * L * W2 + k[4] * L / 6 * W4
    dvar = (k[2] * L) ** 2 * W2 + (k[3] * L / 2) ** 2 * (W4 - W2**2) + 2 * (k[2] * L) * (k[4] * L / 6) * W4
    tol_delay = 10 * abs(k[7] * L / 720 * W6) + 1e-12 * delay
    tol_cov = 10 * abs(k[6] * L / 120 * W6)
    tol_var = 10 * (abs(k[4] * L / 6) ** 2 * W6 + 2 * abs(k[2] * L * k[6] * L / 120) * W6 + 2 * abs(k[3] * L / 2 * k[5] * L / 24) * W6)
    mom = []
    for E in (E0, r["E"]):
        wi, amp = _uppe_inst_freq(uppe, E, t)
        p = amp**2 / np.sum(amp**2)
        tm, wm = np.sum(t * p), np.sum(wi * p)
        mom.append((tm, np.sum((t - tm) ** 2 * p), np.sum((t - tm) * (wi - wm) * p)))
    (m0, v0, c0), (m1, v1, c1) = mom
    fs = 1e15
    return {"delay_fs": float(delay * fs), "delay_err_fs": float((m1 - m0 - delay) * fs), "delay_tol_fs": float(tol_delay * fs),
            "cov": float(cov), "cov_err": float(c1 - c0 - cov), "cov_tol": float(tol_cov),
            "dvar_fs2": float(dvar * fs**2), "dvar_err_fs2": float((v1 - v0 - dvar) * fs**2), "dvar_tol_fs2": float(tol_var * fs**2),
            "gdd_fs2": float(k[2] * L * fs**2), "var0_err": float(abs(v0 - T0**2 / 2) / T0**2), "T0_fs": T0 * fs,
            "bar": rho / uppe.BORZSONYI_DENSITY, "L_cm": L * 100}


def _uppe_kerr():
    """Kerr only, in vacuum, plane wave (1e14 W/cm^2, 30 fs, n2 = 1e-23 m^2/W, k0 n2 I L = 0.02): the field against the
    exact steepened carrier E0(tau - 2 eps0 n2 E^2 L) (Newton per sample), the energy, and the fundamental's phase at the
    peak against the CW closed form x - atan(J1(x)/J0(x)) and against k0 n2 I L."""
    from ultrafastq.propagation import uppe
    from ultrafastq.propagation.driver_rzt import EPS0, C, Gas
    lam, n2, I0, phi = 800e-9, 1e-23, 1e18, 0.02
    w0c = 2 * np.pi * C / lam
    k0 = w0c / C
    L = phi / (k0 * n2 * I0)
    T0 = 30e-15 / (2 * np.sqrt(np.log(2)))
    t = (np.arange(8192) - 4096) * lam / C / 64
    amp = np.sqrt(2 * I0 / (EPS0 * C))

    def pulse(s):
        return amp * np.exp(-s**2 / (2 * T0**2)) * np.cos(w0c * s)
    E0 = pulse(t)
    beta = 2 * EPS0 * n2
    Ex = E0.copy()
    for _ in range(50):
        s = t - beta * L * Ex**2
        dE0 = amp * np.exp(-s**2 / (2 * T0**2)) * (-s / T0**2 * np.cos(w0c * s) - w0c * np.sin(w0c * s))
        step = (Ex - pulse(s)) / (1 + dE0 * 2 * beta * L * Ex)
        Ex = Ex - step
        if np.max(np.abs(step)) < 1e-14 * amp:
            break
    oob = float(2 * np.sum(np.abs(np.fft.rfft(Ex))[t.size // 4:]) / t.size / amp)
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], Gas(n2=n2, rho_nt=0.0, plasma=False, losses=False), species=None, rtol=1e-10)
    band = (0.0, 2 * w0c)
    Ain = uppe.envelope_from_field(E0, t, lam, band)
    Aout = uppe.envelope_from_field(r["E"], t, lam, band)
    i = int(np.argmax(np.abs(Ain)))
    ph = float(np.angle(Aout[i] / Ain[i]))
    x = 2 * k0 * n2 * I0 * L
    j0, j1 = _uppe_bessel01(x)
    cw = x - math.atan(j1 / j0)
    tol = 1 / (w0c * T0) ** 2
    return {"field": float(np.max(np.abs(r["E"] - Ex)) / amp), "field_tol": 3 * oob + 1e-8, "out_of_band": oob,
            "energy": float(abs(r["energy"][1] / r["energy"][0] - 1)), "kerr_work": float(abs(r["kerr_work"][1]) / r["energy"][0]),
            "phase_cw": ph / cw - 1, "phase_spm": ph / (k0 * n2 * I0 * L) - 1, "tol_cw": tol, "tol_spm": tol + phi**2 / 6,
            "phi": phi, "cw_over_spm": cw / (k0 * n2 * I0 * L) - 1}


def _uppe_blue():
    """Ionization (ADK, argon) and the free-electron current only, plane wave in vacuum (2e14 W/cm^2, 60 fs, 0.1 bar):
    the fundamental's instantaneous-frequency shift against (k0 / 2 rho_c) d/dtau int rho_bar dz (rho_bar: the density
    low-passed below omega0), tolerance (omega0 sigma)^-2 + phi_max / (omega0 sigma) of the largest shift."""
    from ultrafastq.propagation import uppe
    from ultrafastq.propagation.driver_rzt import AU_INTENSITY_WM2, EPS0, ME, QE, C, Gas
    lam, I0, fwhm, phi_max, Ip = 800e-9, 2e18, 60e-15, 0.05, 0.5792
    w0c = 2 * np.pi * C / lam
    k0 = w0c / C
    rho_c = EPS0 * ME * w0c**2 / QE**2
    T0 = fwhm / (2 * np.sqrt(np.log(2)))
    t = (np.arange(8192) - 4096) * lam / C / 32
    E0 = np.sqrt(2 * I0 / (EPS0 * C)) * np.exp(-t**2 / (2 * T0**2)) * np.cos(w0c * t)
    gas = Gas(n2=0.0, rho_nt=2.5e24, Ip=Ip, rate_model="adk", plasma=True, losses=False)
    rho_end = float(uppe.propagate_uppe(E0, t, None, [0.0, 1e-9], gas, species=None, kerr=False)["rho_axis"][0, -1])
    L = phi_max * 2 * rho_c / (k0 * rho_end)
    zs = np.linspace(0.0, L, 9)
    r = uppe.propagate_uppe(E0, t, None, zs, gas, species=None, kerr=False, rtol=1e-9)
    band = (0.5 * w0c, 1.5 * w0c)
    w_in, a_in = _uppe_inst_freq(uppe, E0, t, band)
    w_out, _ = _uppe_inst_freq(uppe, r["E"], t, band)
    dt = t[1] - t[0]
    rho = r["rho_axis"]
    drho = np.zeros_like(rho)
    drho[:, 1:-1] = (rho[:, 2:] - rho[:, :-2]) / (2 * dt)
    X = np.fft.rfft(drho, axis=1)
    X[:, 2 * np.pi * np.fft.rfftfreq(t.size, dt) >= w0c] = 0.0
    simpson = np.array([1, 4, 2, 4, 2, 4, 2, 4, 1]) * (zs[1] - zs[0]) / 3
    shift = k0 / (2 * rho_c) * np.einsum("z,zt->t", simpson, np.fft.irfft(X, n=t.size, axis=1))
    F0 = np.sqrt(I0 / AU_INTENSITY_WM2)
    sigma = T0 * np.sqrt(3 * F0 / (2 * (2 * Ip) ** 1.5))
    sel = a_in > 0.1 * a_in.max()
    big = float(np.max(np.abs(shift[sel])))
    return {"rel": float(np.max(np.abs(w_out - w_in - shift)[sel]) / big), "tol": 1 / (w0c * sigma) ** 2 + phi_max / (w0c * sigma),
            "shift_over_w0": float(np.max(shift[sel]) / w0c), "guard": float(np.max(shift[sel]) / (0.5 * phi_max / (np.sqrt(2 * np.pi) * sigma))),
            "ionization": rho_end / 2.5e24, "L_um": L * 1e6, "sigma_fs": sigma * 1e15}


def _uppe_drude():
    """A uniform pre-formed plasma (1e24 m^-3) with Drude collisions (100 fs), plane wave in vacuum, 1 mm: every frequency
    against exp(-(omega_p^2 L / 2c) / (nu_c - i omega)); without collisions the energy."""
    from ultrafastq.propagation import uppe
    from ultrafastq.propagation.driver_rzt import EPS0, ME, QE, C, Gas
    lam = 800e-9
    w0c = 2 * np.pi * C / lam
    t = (np.arange(2048) - 1024) * lam / C / 16
    E0 = 1e9 * np.exp(-t**2 / (2 * (20e-15) ** 2)) * np.cos(w0c * t)
    rho0, tau_c, L = 1e24, 100e-15, 1e-3
    gas = Gas(n2=0.0, rho_nt=2.5e25, plasma=True, losses=False)
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], gas, species=None, kerr=False, ionization=False, electron_density0=rho0,
                            collision_time=tau_c, rtol=1e-10)
    wp2 = QE**2 * rho0 / (EPS0 * ME)
    exact = np.exp(-(wp2 * L / (2 * C)) / (1 / tau_c - 1j * r["omega"]))
    a0 = r["axis_amplitude"][0]
    sel = np.abs(a0) > 1e-3 * np.abs(a0).max()
    r2 = uppe.propagate_uppe(E0, t, None, [0.0, L], gas, species=None, kerr=False, ionization=False, electron_density0=rho0,
                             rtol=1e-10)
    m = int(np.argmin(np.abs(r["omega"] - w0c)))
    return {"transfer": float(np.max(np.abs(r["axis_amplitude"][1] / a0 - exact)[sel])),
            "energy": float(abs(r2["energy"][1] / r2["energy"][0] - 1)), "phase_w0": float(-np.angle(exact[m])),
            "absorption_w0": float(1 - abs(exact[m]))}


def _uppe_energy():
    """The energy theorem dU/dz = -int int E (dP/dt + J): a focused beam in argon (Kerr, Sellmeier index, pre-formed
    plasma; conserved), a plane wave with Kerr, ionization, plasma and losses (the works), the ionization energy I_p per
    electron, and the work of the free-electron current over a thin slab against the drift energy of electrons born at
    rest."""
    from ultrafastq.propagation import uppe
    from ultrafastq.propagation.driver_rzt import EPS0, HARTREE_J, ME, QE, C, Gas
    from ultrafastq.propagation.hankel import QDHT
    from ultrafastq.propagation.harmonic_rz import gaussian_driver
    from ultrafastq.semiclassical.sfa import adk_rate_absolute
    lam, Ip = 800e-9, 0.5792
    w0c = 2 * np.pi * C / lam
    w0 = 40e-6
    zR = np.pi * w0**2 / lam
    q = QDHT(32, 5 * w0 * np.sqrt(2))
    t = (np.arange(512) - 256) * lam / C / 16
    A = np.sqrt(3e17) * gaussian_driver(q.r, -zR, w0, 2 * zR)[:, None] * np.exp(-t**2 / (2 * (10e-15) ** 2))[None, :]
    r = uppe.propagate_uppe(uppe.field_from_envelope(A, t, lam), t, q, [0.0, zR, 2 * zR], Gas(n2=1e-23, rho_nt=2.5e25, plasma=True,
                            losses=False), species="Ar", ionization=False, electron_density0=1e23, rtol=1e-9)
    focused = float(np.max(np.abs(r["energy"] / r["energy"][0] - 1)))
    peak_ratio = float(r["peak_intensity"][1] / r["peak_intensity"][0])
    T0 = 30e-15 / (2 * np.sqrt(np.log(2)))
    t = (np.arange(4096) - 2048) * lam / C / 32
    E0 = np.sqrt(2 * 2e18 / (EPS0 * C)) * np.exp(-t**2 / (2 * T0**2)) * np.cos(w0c * t)
    L = 2e-4
    r = uppe.propagate_uppe(E0, t, None, [0.0, L / 2, L], Gas(n2=1e-24, rho_nt=2.5e24, Ip=Ip, rate_model="adk", plasma=True,
                            losses=True), species="Ar", rtol=1e-9)
    works = r["kerr_work"] + r["ionization_energy"] + r["plasma_work"]
    theorem = float(np.max(np.abs(r["energy"][0] - r["energy"] - works)) / r["energy"][0])
    ion = float(abs(Ip * HARTREE_J * r["electrons"][-1] / r["ionization_energy"][-1] - 1))
    dz = 1e-9
    s = uppe.propagate_uppe(E0, t, None, [0.0, dz], Gas(n2=0.0, rho_nt=2.5e24, Ip=Ip, rate_model="adk", plasma=True, losses=False),
                            species=None, kerr=False, rtol=1e-12)
    w = adk_rate_absolute(np.abs(E0) / uppe.E_AU, Ip) / 2.4188843265857e-17
    om = 2 * np.pi * np.fft.rfftfreq(t.size, t[1] - t[0])
    G = np.zeros(om.size, complex)
    G[1:] = np.fft.rfft(E0)[1:] / (1j * om[1:])
    G[-1] = 0.0
    prim = np.fft.irfft(G, n=t.size)
    drift = QE**2 / (2 * ME) * np.sum(w * (2.5e24 - s["rho_axis"][0]) * (prim[-1] - prim) ** 2) * (t[1] - t[0])
    return {"focused": focused, "peak_ratio": peak_ratio, "theorem": theorem, "ion_per_electron": ion,
            "drift": float(abs(s["plasma_work"][1] / dz / drift - 1)), "ion_over_U": float(r["ionization_energy"][-1] / r["energy"][0]),
            "plasma_over_U": float(r["plasma_work"][-1] / r["energy"][0])}


def _uppe_sellmeier():
    """The Borzsonyi index at its own conditions (1 bar, 273.15 K) against the library's refractivities at 800 nm, and
    argon's group-velocity dispersion there."""
    from ultrafastq.propagation import uppe
    from ultrafastq.propagation.driver_rzt import C
    from ultrafastq.propagation.phasematching import GAS_DELTA_N_800
    w0c = 2 * np.pi * C / 800e-9
    rel = {g: float((uppe.gas_index(w0c, g, uppe.BORZSONYI_DENSITY) - 1) / GAS_DELTA_N_800[g] - 1) for g in ("He", "Ne", "Ar", "Kr")}
    k2 = float(uppe.dispersion_coefficients("Ar", uppe.BORZSONYI_DENSITY, 800e-9)["k"][2])
    return {"rel": rel, "worst": max(abs(v) for v in rel.values()), "k2_ar_fs2_per_m": k2 * 1e30,
            "n_minus_1_ar": float(uppe.gas_index(w0c, "Ar", uppe.BORZSONYI_DENSITY) - 1)}


def _uppe_envelope_case(fwhm, rho_nt, upto=4, n_r=48, nz=200):
    """One duration of cell uppe-envelope-limit: a focused argon jet (2 cm, w0 = 100 um focused at its middle, 1.2e14
    W/cm^2, Kerr n2 = 1e-24 m^2/W, k'' = 2e-30 s^2/m, ADK, plasma and losses) through the UPPE in the driver band with the
    envelope model's dispersion, and through propagate_driver; the on-axis (first radial point) peak intensities (the
    parabola through ln I), energies and works at the output positions up to index ``upto`` of five."""
    from ultrafastq.propagation import uppe
    from ultrafastq.propagation.driver_rzt import EPS0, ME, QE, C, Gas, propagate_driver
    from ultrafastq.propagation.hankel import QDHT
    from ultrafastq.propagation.harmonic_rz import gaussian_driver
    lam, w0, L, I0 = 800e-9, 100e-6, 0.02, 1.2e18
    w0c = 2 * np.pi * C / lam
    period = lam / C
    T0 = fwhm / (2 * np.sqrt(np.log(2)))
    zR = np.pi * w0**2 / lam
    q = QDHT(n_r, 3.5 * w0 * np.sqrt(1 + (L / 2 / zR) ** 2))
    gas = Gas(n2=1e-24, k2=2e-30, rho_nt=rho_nt, Ip=0.5792, rate_model="adk", plasma=True, losses=True)
    nt = int(2 ** np.ceil(np.log2(12 * T0 / (period / 16))))
    t = (np.arange(nt) - nt // 2) * period / 16
    prof = np.sqrt(I0) * gaussian_driver(q.r, -L / 2, w0, 2 * zR)
    zo = -L / 2 + np.linspace(0, L, 5)
    u = uppe.propagate_uppe(uppe.field_from_envelope(prof[:, None] * np.exp(-t**2 / (2 * T0**2))[None, :], t, lam), t, q,
                            zo[: upto + 1], gas, dispersion="gvd", omega_window=(0.25 * w0c, 1.75 * w0c), rtol=1e-7,
                            record_fields=True)
    Iu = [_uppe_peak(np.abs(uppe.envelope_from_field(f[0], t, lam)) ** 2) for f in u["fields"]]
    td = (np.arange(nt // 2) - nt // 4) * 2 * (t[1] - t[0])
    zd = np.linspace(-L / 2, L / 2, nz + 1)
    d = propagate_driver(prof[:, None] * np.exp(-td**2 / (2 * T0**2))[None, :], td, q, zd[: upto * (nz // 4) + 1], gas,
                         wavelength=lam, record_every=nz // 4, record_fields="full")
    Id = [_uppe_peak(np.abs(a[0]) ** 2) for a in d["A_full"]]
    k0, rho_c = w0c / C, EPS0 * ME * w0c**2 / QE**2
    return {"fwhm_fs": fwhm * 1e15, "rho_nt": rho_nt, "wT": float(w0c * T0), "z": [float(v) for v in zo[: upto + 1]],
            "I_uppe": Iu, "I_env": Id, "U_uppe": [float(v) for v in u["energy"]], "U_env": [float(v) for v in d["energy"]],
            "plasma_work": [float(v) for v in u["plasma_work"]], "ion_uppe": [float(v) for v in u["ionization_energy"]],
            "ion_env": [float(v) for v in d["ionization_energy"]], "rho_max_env": [float(v) for v in d["rho_max"]],
            "phases": float(k0 * L * np.max(d["rho_max"]) / (2 * rho_c) + k0 * gas.n2 * I0 * L), "steps": int(u["steps"]),
            "n_r": n_r, "nt": nt, "nz": nz, "I0": I0, "I_vacuum_focus": float(I0 * np.exp(-2 * q.r[0] ** 2 / w0**2))}


def _uppe_c10_summary(rows):
    """The cell's numbers from the three durations: the largest |I_uppe/I_env - 1| along z, the bound (phi_pl + phi_K) /
    (omega0 T0), the energy residual max |dU_uppe - dU_env + W_plasma| / U0 and its bound U_ion / (omega0 T0 U0), the
    ionization energies, and the halving ratio."""
    out = []
    for r in rows:
        Iu, Id = np.array(r["I_uppe"]), np.array(r["I_env"])
        Uu, Ue = np.array(r["U_uppe"]), np.array(r["U_env"])
        U0 = Uu[0]
        dU = (Uu - Uu[0]) - (Ue - Ue[0]) * U0 / Ue[0]
        res = float(np.max(np.abs(dU + np.array(r["plasma_work"]))) / U0)
        out.append({"fwhm_fs": r["fwhm_fs"], "wT": r["wT"], "dI": float(np.max(np.abs(Iu / Id - 1))), "bound": r["phases"] / r["wT"],
                    "energy_residual": res, "energy_tol": r["ion_uppe"][-1] / r["wT"] / U0,
                    "energy_difference": float(-dU[-1] / U0), "plasma_work": r["plasma_work"][-1] / U0,
                    "ion_rel": r["ion_uppe"][-1] / (r["ion_env"][-1] * U0 / Ue[0]) - 1, "ion_tol": 1 / r["wT"],
                    "focus_vs_vacuum": float(Iu[2] / r["I_vacuum_focus"] - 1)})
    return out


def part_uppe() -> dict:
    out = {"checks": {}}
    for name, fn in (("sellmeier", _uppe_sellmeier), ("beam", _uppe_beam), ("dispersion", _uppe_dispersion),
                     ("kerr", _uppe_kerr), ("blue", _uppe_blue), ("drude", _uppe_drude), ("energy", _uppe_energy)):
        t0 = time.time()
        out["checks"][name] = fn()
        print(f"uppe: check {name} ({time.time() - t0:.0f} s)", flush=True)
    rows = []
    for fwhm, rho in ((20e-15, 5e24), (40e-15, 2.5e24), (80e-15, 1.25e24)):
        t0 = time.time()
        rows.append(_uppe_envelope_case(fwhm, rho))
        print(f"uppe: cell uppe-envelope-limit at {fwhm * 1e15:.0f} fs ({time.time() - t0:.0f} s)", flush=True)
    cases = _uppe_c10_summary(rows)
    ratio = cases[1]["dI"] / cases[0]["dI"]
    r0 = rows[0]
    out["c10"] = {"rows": rows, "cases": cases, "ratio": ratio, "ratio_80_40": cases[2]["dI"] / cases[1]["dI"],
                  "difference": abs(ratio - 0.5), "tolerance": 0.15,
                  "regression": {"fwhm_fs": r0["fwhm_fs"], "rho_nt": r0["rho_nt"], "n_r": r0["n_r"], "nz": r0["nz"],
                                 "I_uppe": r0["I_uppe"][1], "I_env": r0["I_env"][1], "U_uppe": r0["U_uppe"][1],
                                 "plasma_work": r0["plasma_work"][1]}}
    out["figure"] = {"fwhm_fs": [c["fwhm_fs"] for c in cases], "wT": [c["wT"] for c in cases], "dI": [c["dI"] for c in cases],
                     "bound": [c["bound"] for c in cases], "energy_difference": [c["energy_difference"] for c in cases],
                     "plasma_work": [c["plasma_work"] for c in cases]}
    return out


# --------------------------------------------------------------------------------------- thick
def _thick_slab():
    """Sellmeier slabs against the closed-form slab (maxwell_thick.slab_vs_fresnel): 0.5 um of LiNbO3 (e ray, the three
    poles of Zelmon et al.) with a pulse at 1.5 um on grids of 150 and 75 bohr; 1 um of GaSe (o ray, Kato et al.: two
    poles on eps_inf, the D update) with a pulse at 3 um on a grid of 300 bohr."""
    from ultrafastq.solids.maxwell_thick import slab_vs_fresnel
    from ultrafastq.solids.sellmeier import GASE_O_KATO, LINBO3_E_ZELMON

    def keep(r):
        return {"error": float(r["error"]), "phase_error": float(r["phase_error"]), "balance": float(r["balance"]),
                "n_freq": int(r["n_freq"]), "band_um": [float(x) for x in r["band_um"]], "dz": float(r["dz"]),
                "thickness_bohr": float(r["thickness_bohr"]), "transmitted": float(r["transmitted"]),
                "reflected": float(r["reflected"])}
    ln = [keep(slab_vs_fresnel(LINBO3_E_ZELMON, 1.5, 0.5, dz)) for dz in (150.0, 75.0)]
    ga = keep(slab_vs_fresnel(GASE_O_KATO, 3.0, 1.0, 300.0, tau=600.0, t0=2600.0, t_end=8000.0))
    return {"linbo3": ln, "gase": ga, "ratio": ln[0]["error"] / ln[1]["error"], "thickness_um": 0.5, "wavelength_um": 1.5,
            "gase_thickness_um": 1.0, "gase_wavelength_um": 3.0, "gase_eps_inf": float(GASE_O_KATO.A)}


def _thick_pml():
    """The CPML (cubic grading, design reflection 1e-8) against a single-cycle pulse (spectrum 0.01-0.25 a.u.) on a grid of
    40 bohr: 20 cells, 20 cells with the complex-frequency-shifted stretching (kappa_max = 2, alpha_max = 0.01), 40 cells,
    and the first-order Mur end of maxwell_film; the energy balance of a semi-infinite LiNbO3 crystal that runs into the
    layer (the Poynting flux inside it), on grids of 150 and 75 bohr."""
    from ultrafastq.solids.maxwell_thick import LorentzPoleMedium, pml_reflection, propagate_thick
    from ultrafastq.solids.sellmeier import BOHR_PER_MICRON, LINBO3_E_ZELMON, omega_from_wavelength

    def single_cycle(t):
        x = (np.asarray(t, float) - 80.0) / 12.0
        return 0.01 * (-x) * np.exp(-0.5 * x * x)
    out = {}
    for name, kw in (("r20", {"pml_cells": 20}), ("cfs", {"pml_cells": 20, "pml_kappa": 2.0, "pml_alpha": 0.01}),
                     ("r40", {"pml_cells": 40}), ("mur", {"boundary": "mur"})):
        out[name] = float(pml_reflection(single_cycle, 260.0, dz=40.0, **kw)["max_relative"])
    w1 = float(omega_from_wavelength(1.5))

    def pulse(t):
        t = np.asarray(t, float)
        return 0.01 * np.exp(-((t - 1300.0) / 300.0) ** 2) * np.sin(w1 * (t - 1300.0))
    bal = []
    for dz in (150.0, 75.0):
        fl = propagate_thick(LorentzPoleMedium(LINBO3_E_ZELMON), pulse, 3000.0, thickness=0.5 * BOHR_PER_MICRON, dz=dz,
                             back="medium")["fluence"]
        bal.append(float(abs(fl["incident"] - fl["transmitted"] - fl["reflected"] - fl["work_on_medium"]) / fl["incident"]))
    out.update({"semi_infinite": bal, "semi_infinite_ratio": bal[0] / bal[1], "cells": 20, "design_reflection": 1e-8,
                "dz": 40.0})
    return out


def _thick_dk(q, wavelength_um, ppw):
    """The grid's phase mismatch k_grid(q w) - q k_grid(w) of harmonic q in LiNbO3 (e ray) over the Sellmeier one, minus
    1, with ``ppw`` points per harmonic wavelength in the crystal and S = 1/2 (closed forms of maxwell_thick)."""
    from ultrafastq.solids.maxwell_film import C_AU
    from ultrafastq.solids.maxwell_thick import discrete_epsilon, grid_wavenumber
    from ultrafastq.solids.sellmeier import LINBO3_E_ZELMON, omega_from_wavelength
    poles = LINBO3_E_ZELMON.poles()
    w = float(omega_from_wavelength(wavelength_um))
    dz = 2 * np.pi * C_AU / (q * w) / float(np.sqrt(poles.epsilon(q * w).real)) / float(ppw)
    dt = 0.5 * dz / C_AU
    grid = float(grid_wavenumber(discrete_epsilon(poles, q * w, dt), q * w, dz, dt)
                 - q * grid_wavenumber(discrete_epsilon(poles, w, dt), w, dz, dt))
    medium = q * w / C_AU * float(np.sqrt(poles.epsilon(q * w).real) - np.sqrt(poles.epsilon(w).real))
    return grid / medium - 1.0


def _thick_green(q, wavelength_um):
    """The closed form of maxwell_thick.harmonic_steady_state (with the vacuum face) against a direct solve of the grid's
    harmonic equation E_{n+1} - 2 E_n + E_{n-1} + 4 sin^2(q w dt / 2) eps_d / S^2 E_n = P_n on a finite grid (40 vacuum
    nodes, 700 crystal nodes, a nonlinear region of 500 nodes ending in a cos^2 taper of 100, outgoing waves at both
    ends; LiNbO3, 18 points per harmonic wavelength), relative to the largest amplitude."""
    from ultrafastq.solids.maxwell_film import C_AU
    from ultrafastq.solids.maxwell_thick import discrete_epsilon, grid_wavenumber, harmonic_steady_state
    from ultrafastq.solids.sellmeier import LINBO3_E_ZELMON, omega_from_wavelength
    poles = LINBO3_E_ZELMON.poles()
    S, w = 0.5, float(omega_from_wavelength(wavelength_um))
    dz = 2 * np.pi * C_AU / (q * w) / float(np.sqrt(poles.epsilon(q * w).real)) / 18.0
    dt = S * dz / C_AU
    eps_q = complex(discrete_epsilon(poles, q * w, dt))
    k, k0 = complex(grid_wavenumber(eps_q, q * w, dz, dt)), complex(grid_wavenumber(1.0, q * w, dz, dt))
    k1 = complex(grid_wavenumber(discrete_epsilon(poles, w, dt), w, dz, dt))
    idx = np.arange(-40, 700)
    prof = np.where(idx < 0, 0.0, np.cos(0.5 * np.pi * np.clip((idx - 400) / 100.0, 0, 1)) ** 2) * (idx < 500)
    A = np.diag(-2.0 + 4 * np.sin(0.5 * q * w * dt) ** 2 / S**2 * np.where(idx < 0, 1.0, eps_q))
    A += np.diag(np.ones(idx.size - 1), 1) + np.diag(np.ones(idx.size - 1), -1)
    A[0, 0] += np.exp(1j * k0 * dz)                                   # outgoing into the vacuum
    A[-1, -1] += np.exp(1j * k * dz)                                  # outgoing into the crystal
    E = np.linalg.solve(A, prof * np.exp(1j * q * k1 * idx * dz))
    nodes = np.arange(0, 700, 7)
    F = harmonic_steady_state(q, k1, k, prof[40:], nodes, dz, k_front=k0)
    return float(np.max(np.abs(F - E[40 + nodes])) / np.max(np.abs(E[40 + nodes])))


def _thick_harmonic(q, curves=False):
    """Harmonic q of a plane wave in LiNbO3 (e ray), undepleted, at 41 depths over 3.3 coherence lengths of the grid with
    18 points per harmonic wavelength (maxwell_thick.harmonic_vs_closed_form): q = 2 at 1.064 um with chi2 from d33 =
    25.2 pm/V (Shoji et al.) and E0 = 2e-5 a.u.; q = 3 at 2.0 um with an illustrative chi3 = 0.5 a.u. and E0 = 1e-4 a.u.;
    with the closed form against a direct solve and the grid's phase mismatch against the Sellmeier one at 18 and 36
    points per wavelength.  With ``curves``, the figure's curves (every other node of the region)."""
    from ultrafastq.solids.maxwell_thick import harmonic_vs_closed_form
    from ultrafastq.solids.sellmeier import LINBO3_D_SHOJI, chi2_from_d
    lam, chi, E0 = (1.064, float(chi2_from_d(LINBO3_D_SHOJI["d33"][1.064])), 2e-5) if q == 2 else (2.0, 0.5, 1e-4)
    r = harmonic_vs_closed_form(q, lam, chi, E0)
    out = {k: float(r[k]) for k in ("exact", "law", "law_medium", "harmonic_over_pump", "dk_grid", "dk_medium",
                                    "coherence_length_grid_um", "coherence_length_medium_um", "dz", "ppw", "span")}
    rel = [_thick_dk(q, lam, p) for p in (18.0, 36.0)]
    out.update({"n_max": int(r["n_max"]), "n_probes": int(len(r["depth_um"])), "steps": int(r["steps"]),
                "newton_iterations": int(r["newton_iterations"]), "wavelength_um": lam, "chi": chi, "E0": E0,
                "green": _thick_green(q, lam), "dk_rel": rel, "dk_ratio": rel[0] / rel[1]})
    if curves:
        sel = np.unique(np.r_[np.arange(0, len(r["depth_all_um"]), 2), len(r["depth_all_um"]) - 1])

        def lst(a, s=slice(None)):
            return [float(f"{x:.9g}") for x in np.asarray(a, float)[s]]
        out["curves"] = {"depth_um": lst(r["depth_um"]), "intensity": lst(r["intensity"]), "closed_form": lst(r["closed_form"]),
                         "depth_all_um": lst(r["depth_all_um"], sel), "closed_form_all": lst(r["closed_form_all"], sel),
                         "law_all": lst(r["law_all"], sel), "law_medium_all": lst(r["law_medium_all"], sel),
                         "coherence_length_grid_um": out["coherence_length_grid_um"],
                         "coherence_length_medium_um": out["coherence_length_medium_um"], "wavelength_um": lam,
                         "d33_pm_per_V": float(LINBO3_D_SHOJI["d33"][1.064]), "ppw": out["ppw"], "span": out["span"]}
    return out


def _thick_film_limit():
    """Cell maxwell-thick-film-limit (maxwell_thick.film_limit): a film of one node of 40 bohr driven by 0.003 a.u. at
    0.057 a.u. (tau 60 a.u.), as maxwell_film's Lorentz medium and as the SBE of the Rice-Mele chain (8 k points, T2 =
    200 a.u., 1e-4 cells per bohr^3), through maxwell_film.propagate_film and through propagate_thick with the film's
    grid and Mur ends (the SBE as BatchedSBEMedium), then with the CPML ends."""
    from ultrafastq.solids.maxwell_thick import film_limit
    r = {k: float(v) for k, v in film_limit().items()}
    r.update({"dz": 40.0, "n_k": 8, "T2": 200.0, "omega": 0.057, "tau": 60.0, "cell_density": 1e-4})
    return r


def _thick_nonlinear():
    """A 1.5 um pulse (0.005 a.u.) through 0.5 um of LiNbO3 (e ray) on a grid of 150 bohr with chi2 from d33 = 25.2 pm/V
    and an illustrative chi3 = 100 a.u.: the energy balance, the work left in the lossless medium and the share of the
    transmitted energy at 1.5-2.5 omega."""
    from ultrafastq.solids.maxwell_thick import slab_vs_fresnel
    from ultrafastq.solids.sellmeier import LINBO3_D_SHOJI, LINBO3_E_ZELMON, chi2_from_d
    r = slab_vs_fresnel(LINBO3_E_ZELMON, 1.5, 0.5, 150.0, E0=0.005, chi2=float(chi2_from_d(LINBO3_D_SHOJI["d33"][1.064])),
                        chi3=100.0)
    out = {k: float(r[k]) for k in ("balance", "work", "share_2w", "share_3w", "transmitted", "reflected")}
    out.update({"newton_iterations": int(r["newton_iterations"]), "chi3": 100.0, "E0": 0.005})
    return out


def _thick_identities():
    """The four published Sellmeier sets against their poles (away from the infrared poles), Kato's form A + sum B /
    (lambda^2 - C) against its exact map, the closed Tauc-Lorentz eps_1 (illustrative parameters) against the numerical
    Kramers-Kronig transform of its eps_2, and an exactly two-pole dielectric function fitted back."""
    from ultrafastq.solids.sellmeier import (
        GASE_O_KATO,
        LorentzPoles,
        TaucLorentz,
        fit_lorentz_poles,
        omega_from_wavelength,
        published_sellmeier,
    )
    sets = published_sellmeier()
    poles = 0.0
    for name in sorted(sets):
        s = sets[name]
        lo, hi = s.wavelength_range_um
        lam = np.linspace(lo, min(hi, 20.0), 300)
        lam = lam[np.min(np.abs(lam[:, None] ** 2 - np.asarray(s.C)[None, :]), axis=1) > 1.0]
        n2 = s.n_squared(lam)
        poles = max(poles, float(np.max(np.abs(s.poles().epsilon(omega_from_wavelength(lam)) - n2) / np.abs(n2))))
    lam = np.linspace(0.8, 20.0, 200)
    kato = 10.6409 + 0.3788 / (lam**2 - 0.1232) + 7090.7 / (lam**2 - 2216.3)
    inverse = float(np.max(np.abs(GASE_O_KATO.n_squared(lam) / kato - 1)))
    tl = TaucLorentz(A=100.0, E0=3.5, C=2.5, Eg=1.3, eps_inf=1.2)
    E = np.array([0.3, 1.0, 1.29, 1.31, 2.0, 3.5, 6.0, 12.0])
    kk = float(np.max(np.abs(tl.epsilon1(E) - tl.epsilon1_kramers_kronig(E))))
    true = LorentzPoles(1.5, (0.1, 0.3), (2.0, 1.0), (0.01, 0.05))
    w = np.linspace(0.02, 0.2, 120)
    fit = fit_lorentz_poles(true.epsilon(w), w, 2)
    p = fit["poles"]
    order = np.argsort(p.omega0)
    par = max(float(np.max(np.abs(np.asarray(g)[order] / np.asarray(t) - 1)))
              for g, t in ((p.omega0, true.omega0), (p.strength, true.strength), (p.gamma, true.gamma)))
    return {"poles": poles, "n_sets": len(sets), "inverse": inverse, "tauc_lorentz": kk, "fit": float(fit["max_abs_error"]),
            "fit_parameters": par, "fit_eps_inf": float(abs(p.eps_inf - 1.5))}


def part_thick() -> dict:
    out = {"checks": {}}
    for name, fn in (("slab", _thick_slab), ("pml", _thick_pml), ("shg", lambda: _thick_harmonic(2, curves=True)),
                     ("thg", lambda: _thick_harmonic(3)), ("c11", _thick_film_limit), ("nonlinear", _thick_nonlinear),
                     ("identities", _thick_identities)):
        t0 = time.time()
        out["checks"][name] = fn()
        print(f"thick: {name} ({time.time() - t0:.1f} s)", flush=True)
    out["figure"] = out["checks"]["shg"].pop("curves")
    out["c11"] = dict(out["checks"]["c11"], tolerance=1e-15)
    t0 = time.time()
    out["dk_table"] = [{"ppw": p, "dk_rel": _thick_dk(2, 1.064, p)} for p in (12.0, 18.0, 24.0, 36.0, 48.0, 72.0, 144.0)]
    print(f"thick: phase-mismatch table ({time.time() - t0:.1f} s)", flush=True)
    return out


# ------------------------------------------------------------------------------------------ dephasing_excitonic
def _dephasing_excitonic_pulse(E0, n_cycles, w=0.014):
    """A sin^2 pulse E0 sin^2(pi t / T) cos(w t) of n_cycles cycles and its duration T (a.u.)."""
    T = n_cycles * 2 * np.pi / w

    def f(t):
        t = np.asarray(t, float)
        return E0 * np.sin(np.pi * t / T) ** 2 * np.cos(w * t)
    return f, T


def _sbe_dephasing_houston():
    """Cell sbe-dephasing-houston (sbe-dephasing-houston): the Wannier (velocity-gauge, orbital-basis) propagator with the smooth operator
    (25 meV) against the Houston-gauge band solver solids.sbe_bands at T2 = 200 a.u.: the Rice-Mele chain (t1 = 0.05,
    t2 = 0.03, delta = 0.06 hartree, a = 8 bohr) on the band solver's 16 k points, a 2-cycle sin^2 pulse of 0.004 a.u. at
    0.014 a.u., 150 and 300 steps per cycle; the difference relative to max |j| and the step-halving errors
    |j(dt) - j(dt/2)| / 3 of both solvers."""
    from ultrafastq.solids.band_models import BandModel
    from ultrafastq.solids.dephasing import sbe_velocity_gauge_dephasing
    from ultrafastq.solids.sbe_bands import sbe_band_basis
    from ultrafastq.solids.tight_binding import rice_mele
    m = rice_mele()
    f, T = _dephasing_excitonic_pulse(0.004, 2)
    bm = BandModel.from_tight_binding(m, n_tab=2048)
    K = -0.5 * bm.period + bm.period * np.arange(16) / 16
    res = {}
    for ppc in (150, 300):
        t = np.linspace(0.0, T, 2 * ppc + 1)
        rec = ppc // 150
        jh = -np.asarray(sbe_band_basis(bm, f, t, n_k=16, T2=200.0, record_every=rec)["j_total"]) / bm.period
        jw = np.asarray(sbe_velocity_gauge_dephasing(m, f, t, k_points=K[:, None], dephasing="smooth", T2=200.0,
                                                     record_every=rec)["current"])
        res[ppc] = (jh, jw)
    sc = float(np.max(np.abs(res[300][0])))
    d1 = float(np.max(np.abs(res[150][1] - res[150][0]))) / sc
    d2 = float(np.max(np.abs(res[300][1] - res[300][0]))) / sc
    ew = float(np.max(np.abs(res[150][1] - res[300][1]))) / 3 / sc
    eh = float(np.max(np.abs(res[150][0] - res[300][0]))) / 3 / sc
    return {"difference": d2, "difference_coarse": d1, "ratio": d1 / d2, "error_wannier": ew, "error_houston": eh,
            "tolerance": ew + eh, "n_k": 16, "T2": 200.0, "width_mev": 25.0, "E0": 0.004, "omega": 0.014, "n_cycles": 2,
            "steps_per_cycle": [150, 300], "n_tab": 2048}


def _dephasing_excitonic_floor(spectra=False):
    """The SSH chain with an avoided crossing of 4 eps = 1e-4 hartree (2.7 meV) at the zone edge (t1 = 0.05 + eps,
    t2 = 0.05 - eps, delta = 0, a = 8 bohr), 16 k points, a 2-cycle sin^2 pulse of 0.003 a.u. at 0.014 a.u., T2 = 200 a.u.:
    the mean of |omega j(omega)|^2 (Hann window) over harmonic orders 40-80 relative to the spectrum's largest value
    (dephasing.high_order_floor), for the plain, smooth and subspace operators (25 meV) and the coherent run at 400 steps
    per cycle with every step recorded (no aliasing below order 200), and for the smooth operator at 800 steps per cycle
    (every second step recorded); also over orders 100-150 and 150-195.  With ``spectra``, the four spectra at 400 steps
    per cycle up to order 200: every point up to order 20, block means of four points (two orders) above."""
    from ultrafastq.solids.dephasing import high_order_floor, sbe_velocity_gauge_dephasing
    from ultrafastq.solids.sbe import harmonic_spectrum
    from ultrafastq.solids.tight_binding import rice_mele
    eps, w = 2.5e-5, 0.014
    m = rice_mele(t1=0.05 + eps, t2=0.05 - eps, delta=0.0)
    f, T = _dephasing_excitonic_pulse(0.003, 2)
    out = {"floors": {}, "high_orders": {}, "gap_mev": 4 * eps * AU_EV * 1e3, "T2": 200.0, "width_mev": 25.0, "n_k": 16,
           "E0": 0.003, "omega": w, "n_cycles": 2, "orders": [40.0, 80.0]}
    curves = {}
    for name, ppc, rec in (("plain", 400, 1), ("smooth", 400, 1), ("subspace", 400, 1), ("coherent", 400, 1),
                           ("smooth_half_step", 800, 2)):
        kind = {"coherent": "plain", "smooth_half_step": "smooth"}.get(name, name)
        r = sbe_velocity_gauge_dephasing(m, f, np.linspace(0.0, T, 2 * ppc + 1), n_k=16, dephasing=kind,
                                         T2=None if name == "coherent" else 200.0, record_every=rec)
        tt, jj = np.asarray(r["t"], float), np.asarray(r["current"], float)
        out["floors"][name] = float(high_order_floor(tt, jj, w, orders=(40.0, 80.0))["mean"])
        out["high_orders"][name] = [float(high_order_floor(tt, jj, w, orders=o)["mean"]) for o in ((100.0, 150.0), (150.0, 195.0))]
        if spectra and ppc == 400:
            q, S = harmonic_spectrum(tt, jj, w)
            S = S / float(np.max(S[q >= 0.5]))
            lo = q <= 20.0 + 1e-9
            hi_q, hi_S = q[~lo & (q <= 200.0 + 1e-9)], S[~lo & (q <= 200.0 + 1e-9)]
            nb = hi_q.size // 4
            qb = np.r_[q[lo], hi_q[: 4 * nb].reshape(nb, 4).mean(axis=1)]
            Sb = np.r_[S[lo], hi_S[: 4 * nb].reshape(nb, 4).mean(axis=1)]
            curves[name] = [float(f"{x:.4g}") for x in Sb]
            curves["orders"] = [float(f"{x:.6g}") for x in qb]
    fl = out["floors"]
    out["ratio_smooth"] = fl["plain"] / fl["smooth"]
    out["ratio_subspace"] = fl["plain"] / fl["subspace"]
    out["half_step_ratio"] = fl["smooth_half_step"] / fl["smooth"]
    if spectra:
        out["spectra"] = dict(curves, window=[40.0, 80.0], gap_mev=out["gap_mev"], T2=200.0, width_mev=25.0)
    return out


def _dephasing_excitonic_distance():
    """gamma(d) = 1/150 a.u. for every separation: the equilibrium form against the band-basis operator with
    T1 = T2 = 150 a.u., the interband form against T2 = 150 a.u. alone (Rice-Mele with B displaced by 2 bohr, 8 k points,
    a 1-cycle sin^2 pulse of 0.004 a.u. at 0.014 a.u., 240 steps), relative to max |j|; the trace with the rate
    2.4e-3 (d - 16)/8 beyond 16 bohr (two lattice constants), zero inside."""
    from ultrafastq.solids.dephasing import sbe_velocity_gauge_dephasing
    from ultrafastq.solids.sbe import sbe_velocity_gauge
    from ultrafastq.solids.tight_binding import rice_mele
    m = rice_mele(separation=2.0)
    f, T = _dephasing_excitonic_pulse(0.004, 1)
    t = np.linspace(0.0, T, 241)

    def rel(a, b):
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))
    eq = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="distance", rate=lambda d: 0.0 * d + 1 / 150.0)["current"]
    ib = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="distance", rate=lambda d: 0.0 * d + 1 / 150.0,
                                      target="interband")["current"]
    cut = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="distance",
                                       rate=lambda d: np.where(d >= 16.0, 2.4e-3 * (d - 16.0) / 8.0, 0.0))
    return {"equilibrium": rel(eq, sbe_velocity_gauge(m, f, t, n_k=8, T2=150.0, T1=150.0)["current"]),
            "interband": rel(ib, sbe_velocity_gauge(m, f, t, n_k=8, T2=150.0)["current"]),
            "trace": float(np.max(np.abs(np.asarray(cut["trace"]) - 1))), "rate": 1 / 150.0, "n_k": 8}


def _dephasing_excitonic_limits():
    """T2 = inf (rate 0 for the distance forms) against the coherent run for every variant, relative to max |j|, and the
    deviation of the smooth operator at T2 = 1e5 and 1e6 a.u. (Rice-Mele with B displaced by 2 bohr, 8 k points, a 1-cycle
    sin^2 pulse of 0.004 a.u. at 0.014 a.u., 240 steps)."""
    from ultrafastq.solids.dephasing import sbe_velocity_gauge_dephasing
    from ultrafastq.solids.sbe import sbe_velocity_gauge
    from ultrafastq.solids.tight_binding import rice_mele
    m = rice_mele(separation=2.0)
    f, T = _dephasing_excitonic_pulse(0.004, 1)
    t = np.linspace(0.0, T, 241)
    coh = np.asarray(sbe_velocity_gauge(m, f, t, n_k=8)["current"])
    scale = float(np.max(np.abs(coh)))
    variants = (("plain", dict(dephasing="plain", T2=np.inf)), ("subspace", dict(dephasing="subspace", T2=np.inf, T1=np.inf)),
                ("smooth", dict(dephasing="smooth", T2=np.inf)), ("distance_equilibrium", dict(dephasing="distance", rate=lambda d: 0.0 * d)),
                ("distance_interband", dict(dephasing="distance", rate=lambda d: 0.0 * d, target="interband")))
    dev = {name: float(np.max(np.abs(np.asarray(sbe_velocity_gauge_dephasing(m, f, t, n_k=8, **kw)["current"]) - coh))) / scale
           for name, kw in variants}
    lin = [float(np.max(np.abs(np.asarray(sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="smooth", T2=T2)["current"])
                               - coh))) / scale for T2 in (1e5, 1e6)]
    return {"variants": dev, "max": max(dev.values()), "deviation_1e5": lin[0], "deviation_1e6": lin[1], "ratio": lin[0] / lin[1]}


def _dephasing_excitonic_jitter():
    """A crystal of isolated dimers (Rice-Mele with t2 = 0: flat bands, one two-level system per cell; t1 = 0.03,
    delta = 0.06 hartree, B displaced by 2 bohr) with the upper band shifted by sigma u, sigma = 0.015 hartree, u ~ N(0, 1)
    at 12 Gauss-Hermite nodes (dephasing.phonon_jitter_ensemble, kind "bands"), a Gaussian pulse of 1e-5 a.u. at the
    transition (tau = 15 a.u., centre 100 a.u.), dt = 1 a.u.: the coherent average of the currents against the closed-form
    linear response 2 |mu|^2 int E(t') S'(t - t') dt', S(tau) = sin(w0 tau) exp(-sigma^2 tau^2 / 2), up to sigma tau = 3,
    relative to its largest value; the central shot at dt = 1 and 1/2 gives the step error (4/3 of the difference).  The
    velocity of BandShifted (Rice-Mele, B displaced by 1.5 bohr, shifts 0.002 and -0.003 hartree) against central
    differences of its Hamiltonian."""
    from ultrafastq.solids.dephasing import BandShifted, phonon_jitter_ensemble, sbe_velocity_gauge_dephasing
    from ultrafastq.solids.tight_binding import rice_mele
    sh = BandShifted(rice_mele(separation=1.5), [0.002, -0.003])
    kq = np.array([[0.11], [0.31]])
    fd = float(np.max(np.abs(sh.grad_H(kq)[:, 0] - (sh.H(kq + 1e-6) - sh.H(kq - 1e-6)) / 2e-6)))
    Delta, J, s, sig = 0.06, 0.03, 2.0, 0.015
    m = rice_mele(t1=J, t2=0.0, delta=Delta, separation=s)
    w0 = float(np.sqrt(Delta**2 + 4 * J**2))
    E0, tc, tau = 1e-5, 100.0, 15.0

    def field(t):
        t = np.asarray(t, float)
        return E0 * np.exp(-((t - tc) ** 2) / (2 * tau**2)) * np.cos(w0 * (t - tc))
    t = np.arange(0.0, tc + 3.0 / sig + 0.5, 1.0)
    kp = np.array([[0.0]])
    ens = phonon_jitter_ensemble(m, field, t, shifts=[0.0, sig], kind="bands", n_shots=12, k_points=kp, record_every=2)
    E, V = m.bands(kp)
    mu = s * np.conj(V[0, 1, 1]) * V[0, 1, 0]
    tq = np.arange(0.0, t[-1] + 1e-9, 0.05)
    Eq = field(tq)
    jan = np.zeros(len(ens["t"]))
    for i, ti in enumerate(ens["t"]):
        n = int(round(ti / 0.05)) + 1
        x = ti - tq[:n]
        Sp = (w0 * np.cos(w0 * x) - sig**2 * x * np.sin(w0 * x)) * np.exp(-0.5 * sig**2 * x**2)
        jan[i] = 2 * abs(mu) ** 2 * np.trapezoid(Eq[:n] * Sp, tq[:n])
    scale = float(np.max(np.abs(jan)))
    err = float(np.max(np.abs(np.asarray(ens["current"]) - jan))) / scale
    one = [np.asarray(sbe_velocity_gauge_dephasing(m, field, np.arange(0.0, t[-1] + 0.25, dt), k_points=kp, record_every=rec)["current"])
           for dt, rec in ((1.0, 2), (0.5, 4))]
    step = float(np.max(np.abs(one[0] - one[1]))) * 4 / 3 / scale
    return {"error": err, "step_error": step, "bound": 1.5 * step + 1e-4, "velocity_fd": fd, "sigma": sig, "w0": w0,
            "n_shots": 12, "sigma_tau_max": 3.0}


def _excitonic_sbe_identity():
    """Cell excitonic-sbe-identity (excitonic-sbe-identity): the soft-Coulomb kernel (s = 0.3, a = 8 bohr, lambda = 100
    bohr) scaled by zero through the full predictor-corrector of excitonic.sbe_excitonic against sbe.sbe_velocity_gauge:
    Rice-Mele with B displaced by 2 bohr, 8 k points, a 1.5-cycle sin^2 pulse of 0.004 a.u. at 0.014 a.u., 300 steps,
    coherent and with T2 = 200, T1 = 1000 a.u.; the smooth operator against dephasing.sbe_velocity_gauge_dephasing; the
    parabolic two-band model (E_g = 0.1 hartree, m_e = 0.5, m_h = 0.8, dipole 2 bohr) in the mixed gauge on a 1D box
    grid of 16 points (half-width 0.6 bohr^-1), driven at 0.05 a.u.; with the interaction the trace."""
    from ultrafastq.solids.dephasing import sbe_velocity_gauge_dephasing
    from ultrafastq.solids.excitonic import BoxKernel, ParabolicTwoBand, box_grid, sbe_excitonic, soft_coulomb_1d
    from ultrafastq.solids.sbe import sbe_velocity_gauge
    from ultrafastq.solids.tight_binding import rice_mele
    m = rice_mele(separation=2.0)
    f, T = _dephasing_excitonic_pulse(0.004, 1.5)
    t = np.linspace(0.0, T, 301)
    zero = soft_coulomb_1d(0.3, 8.0, 100.0).scaled(0.0)
    cases = {}

    def compare(name, a, b):
        cases[name] = {"current": float(np.max(np.abs(np.asarray(a["current"]) - np.asarray(b["current"])))),
                       "population": float(np.max(np.abs(np.asarray(a["conduction_population"]) - np.asarray(b["conduction_population"])))),
                       "identical": bool(np.array_equal(a["current"], b["current"])
                                         and np.array_equal(a["conduction_population"], b["conduction_population"]))}
    compare("coherent", sbe_excitonic(m, f, t, interaction=zero, n_k=8), sbe_velocity_gauge(m, f, t, n_k=8))
    compare("T2_T1", sbe_excitonic(m, f, t, interaction=zero, n_k=8, T2=200.0, T1=1000.0),
            sbe_velocity_gauge(m, f, t, n_k=8, T2=200.0, T1=1000.0))
    compare("smooth", sbe_excitonic(m, f, t, interaction=zero, n_k=8, T2=200.0, dephasing="smooth"),
            sbe_velocity_gauge_dephasing(m, f, t, n_k=8, T2=200.0, dephasing="smooth"))
    pb = ParabolicTwoBand(gap=0.1, mass_e=0.5, mass_h=0.8, dipole=2.0, dim=1)
    V1 = soft_coulomb_1d(0.5, 2.0, 10.0)
    BK = BoxKernel(V1.scaled(0.0), box_grid(0.6, 16, 1))
    f2, T2_ = _dephasing_excitonic_pulse(0.002, 1, w=0.05)
    t2 = np.linspace(0.0, T2_, 301)
    compare("mixed_gauge", sbe_excitonic(pb, f2, t2, kernel=BK), sbe_velocity_gauge(pb, f2, t2, k_points=BK.k))
    rv = sbe_excitonic(pb, f2, t2, kernel=BoxKernel(V1, box_grid(0.6, 16, 1)))
    return {"cases": cases, "max_difference": max(max(c["current"], c["population"]) for c in cases.values()),
            "identical": all(c["identical"] for c in cases.values()), "n_cases": len(cases),
            "trace_with_interaction": float(np.max(np.abs(np.asarray(rv["trace"]) - 1))),
            "sigma_max_with_interaction": float(np.max(rv["sigma_max"]))}


def _dephasing_excitonic_line():
    """The weak-field line of the excitonic SBE (Rice-Mele, soft Coulomb s = 0.5, a = 8 bohr, lambda = 100 bohr, 16 k
    points; E = -dA/dt of a Gaussian vector potential of 1e-5 a.u. at 0.04 a.u., tau = 20 a.u., centre 120 a.u.; the
    current sampled every 4 a.u., Blackman-Harris window over 250-1850 a.u.) at dt = 2 and 1 a.u. against the lowest
    eigenvalue of the full linearized problem on the same grid (excitonic.wannier_equation), with the Richardson value
    (4 w(1) - w(2)) / 3 and the Tamm-Dancoff eigenvalue."""
    from ultrafastq.solids import excitonic
    from ultrafastq.solids.tight_binding import rice_mele
    m = rice_mele()
    K = excitonic.LatticeKernel(m, excitonic.soft_coulomb_1d(0.5, 8.0, 100.0), 16)
    full = excitonic.wannier_equation(m, K)
    tda = excitonic.wannier_equation(m, K, tda=True)
    ex = float(full["energies"][0])
    A0, tc, tau, wc = 1e-5, 120.0, 20.0, 0.04

    def field(t):
        t = np.asarray(t, float)
        g = np.exp(-((t - tc) ** 2) / (2 * tau**2))
        return -A0 * g * (wc * np.cos(wc * (t - tc)) - (t - tc) / tau**2 * np.sin(wc * (t - tc)))
    om, hw = {}, 0.0
    for dt in (2.0, 1.0):
        t = np.arange(0.0, 1850.0 + dt / 2, dt)
        r = excitonic.sbe_excitonic(m, field, t, kernel=K, record_every=int(round(4.0 / dt)))
        pk = excitonic.peak_frequency(r["t"], r["current"], (0.02, 0.05), t_start=250.0)
        om[dt], hw = float(pk["omega"]), float(pk["half_width"])
    osc = np.asarray(full["oscillator"], float)
    rich = (4 * om[1.0] - om[2.0]) / 3
    return {"full": ex, "tda": float(tda["energies"][0]), "tda_shift": float(tda["energies"][0]) - ex,
            "binding": float(full["binding"][0]), "edge": float(full["transition_min"]), "imag_max": float(full["imag_max"]),
            "lowest_brightest": bool(osc[0] >= osc[:3].max()), "omega_dt2": om[2.0], "omega_dt1": om[1.0],
            "offset_dt2": om[2.0] - ex, "offset_dt1": om[1.0] - ex, "ratio": (om[2.0] - ex) / (om[1.0] - ex),
            "richardson": rich - ex, "richardson_tda": rich - float(tda["energies"][0]), "half_width": hw, "n_k": 16}


def _dephasing_excitonic_coulomb2d(extended=False):
    """The 2D two-band parabolic model (m_e = m_h = 2: mu = 1; eps = 1: Ry* = 1/2 hartree; E_g = 1 hartree) with
    V = 1/r on cell-centred box grids of spacing 0.5 and half-widths 8, 16 and 32 bohr^-1 (excitonic.wannier_equation,
    sparse: LOBPCG with the corrected weight -Z(1/2) h at q = 0): the 1s binding E_g - E_1 in Ry*, the 1/L^2 extrapolation
    from L = 16 and 32; the corrected trapezoidal rule for int exp(-q^2)/q d^2q = pi^(3/2) at h = 0.5, 0.25 and 0.125;
    Z(1/2) of the square lattice by Ewald summation at two splittings.  With ``extended``, also L = 64 and the spacings
    0.25 and 0.125 at L = 8."""
    from ultrafastq.solids import excitonic
    pm = excitonic.ParabolicTwoBand(gap=1.0, mass_e=2.0, mass_h=2.0, dim=2)
    V = excitonic.coulomb_2d(1.0)

    def binding(L, n):
        r = excitonic.wannier_equation(pm, excitonic.BoxKernel(V, excitonic.box_grid(L, n, 2)), tda=True, method="sparse",
                                       n_states=1)
        return (1.0 - float(r["energies"][0])) / 0.5
    rows = [{"L": L, "n": int(4 * L), "h": 0.5, "binding": binding(L, int(4 * L))} for L in (8.0, 16.0, 32.0)]
    eb = {r["L"]: r["binding"] for r in rows}
    Z = excitonic.epstein_zeta_half(np.eye(2))
    errs = []
    for h in (0.5, 0.25, 0.125):
        ax = h * np.arange(-int(7 / h), int(7 / h) + 1)
        X, Y = np.meshgrid(ax, ax, indexing="ij")
        q = np.hypot(X, Y)
        s = float(np.sum(np.where(q > 0, np.exp(-(q**2)) / np.where(q > 0, q, 1.0), 0.0))) * h * h - h * Z
        errs.append(abs(s - np.pi**1.5))
    out = {"rows": rows, "monotone": bool(eb[8.0] < eb[16.0] < eb[32.0] < 4.0),
           "truncation_ratio": (4 - eb[16.0]) / (4 - eb[32.0]), "extrapolated": (4 * eb[32.0] - eb[16.0]) / 3,
           "zeta": Z, "zeta_other_splitting": excitonic.epstein_zeta_half(np.eye(2), alpha=0.7),
           "quadrature_errors": errs, "quadrature_ratios": [errs[0] / errs[1], errs[1] / errs[2]]}
    if extended:
        out["extended"] = [{"L": 64.0, "n": 256, "h": 0.5, "binding": binding(64.0, 256)}] + [
            {"L": 8.0, "n": n, "h": 16.0 / n, "binding": binding(8.0, n)} for n in (64, 128)]
    return out


def _dephasing_excitonic_cued():
    """CUED's stored velocity-gauge references (tests 01 and 02: the two-band Dirac model on 2 x 2 and 5 x 2 points,
    T1 = 1000 fs, T2 = 1 fs; benchmarks/data/external/cued_dirac_velocity.json) with the plain, smooth and subspace
    operators (25 meV) at CUED's own step: the largest deviation relative to the largest reference current, the library's
    current brought to CUED's definition as in benchmarks.independent.cued_sbe; the smallest gap 2 A_F |k_y| on the points."""
    from ultrafastq.benchmarks.independent import cued_sbe
    from ultrafastq.solids.dephasing import sbe_velocity_gauge_dephasing
    d = json.loads(cued_sbe._DATA.read_text())
    m = cued_sbe.DiracContinuum()
    out = {"tests": {}, "fermi_velocity": float(m.af)}
    for key, test in sorted(d["tests"].items()):
        nk1, nk2 = int(test["Nk1"]), int(test["Nk2"])
        LE, LO = 0.5, 0.1
        alpha = np.linspace(-0.5 + 1 / (2 * nk1), 0.5 - 1 / (2 * nk1), nk1)
        beta = np.linspace(-0.5 + 1 / (2 * nk2), 0.5 - 1 / (2 * nk2), nk2)
        e, eo = np.array([1.0, 0.0]), np.array([0.0, -1.0])
        kp = np.array([a * LE * e + b * LO * eo for b in beta for a in alpha])
        E0, fr, sig = 5.0 * cued_sbe._MV, 25.0 * cued_sbe._THZ, 50.0 * cued_sbe._FS

        def field(t):
            return E0 * np.exp(-(t**2) / sig**2) * np.sin(2 * np.pi * fr * t)
        dt, n, rec = float(test["dt"]), int(test["n_points"]), int(d["stride"])
        t = float(test["t0"]) + dt * np.arange(n)
        Et = field(t)
        A = -np.concatenate([[0.0], np.cumsum(0.5 * (Et[1:] + Et[:-1]) * dt)])[::rec]
        vv = np.empty(A.size)
        for i, a in enumerate(A):
            ks = kp + a * e
            _, V = m.bands(ks)
            v = m.grad_H(ks)[:, 0]
            vv[i] = float(np.real(np.einsum("ka,kab,kb->", V[:, :, 0].conj(), v, V[:, :, 0])))
        ref = np.asarray(test["j_E_dir"], float)
        row = {"min_gap_ev": float(2 * m.af * np.min(np.abs(kp[:, 1]))) * AU_EV}
        for kind in ("plain", "smooth", "subspace"):
            r = sbe_velocity_gauge_dephasing(m, field, t, direction=[1.0, 0.0], k_points=kp, T1=1000.0 * cued_sbe._FS,
                                             T2=1.0 * cued_sbe._FS, record_every=rec, dephasing=kind)
            j = (np.asarray(r["current"]) * len(kp) + vv) * (LE / nk1) * (LO / nk2) / (2 * np.pi) ** 2
            k = min(j.size, ref.size)
            row[kind] = float(np.max(np.abs(j[:k] - ref[:k])) / np.max(np.abs(ref[:k])))
        out["tests"][key] = row
        print(f"dephasing_excitonic: cued test {key}: " + ", ".join(f"{x} {row[x]:.3e}" for x in ("plain", "smooth", "subspace")), flush=True)
    out["max"] = max(max(r[x] for x in ("plain", "smooth", "subspace")) for r in out["tests"].values())
    out["tolerance"] = 2e-4
    return out


def part_dephasing_excitonic() -> dict:
    out = {"dephasing": {}, "excitonic": {}}
    stages = (("dephasing", "c13", _sbe_dephasing_houston), ("dephasing", "floor", lambda: _dephasing_excitonic_floor(spectra=True)),
              ("dephasing", "distance", _dephasing_excitonic_distance), ("dephasing", "limits", _dephasing_excitonic_limits), ("dephasing", "jitter", _dephasing_excitonic_jitter),
              ("dephasing", "cued", _dephasing_excitonic_cued), ("excitonic", "c14", _excitonic_sbe_identity), ("excitonic", "line", _dephasing_excitonic_line),
              ("excitonic", "coulomb2d", lambda: _dephasing_excitonic_coulomb2d(extended=True)))
    for group, name, fn in stages:
        t0 = time.time()
        out[group][name] = fn()
        print(f"dephasing_excitonic: {group}/{name} ({time.time() - t0:.1f} s)", flush=True)
    try:
        import mpmath
        zc = float(4 * mpmath.zeta(0.5) * mpmath.dirichlet(0.5, [0, 1, 0, -1]))
    except ImportError:
        zc = None
    out["excitonic"]["coulomb2d"]["zeta_closed_form"] = zc
    out["figure"] = out["dephasing"]["floor"].pop("spectra")
    out["c13"] = dict(out["dephasing"]["c13"])
    out["c14"] = {k: out["excitonic"]["c14"][k] for k in ("max_difference", "identical", "n_cases", "cases")}
    return out


# --------------------------------------------------------------------------------- stochastic
def _stochastic_fit(om, od, f0, half=None):
    """Relative error of the FWHM of a Lorentzian plus constant fitted to an absorbance within half (default
    max(3 f0, 1.5)) of 0.3 (None if the fit fails)."""
    from scipy.optimize import curve_fit

    def lor(x, a, x0, f, c):
        return c + a / (1 + (2 * (x - x0) / f) ** 2)
    sel = np.abs(om - 0.3) < (max(3 * f0, 1.5) if half is None else half)
    try:
        p, _ = curve_fit(lor, om[sel], od[sel], p0=[1.0, 0.3, f0, 0.1], maxfev=5000)
    except RuntimeError:
        return None
    return float(abs(p[2]) / f0 - 1)


def _stochastic_width_study(duration, Ns, seeds):
    """The fitted width of a line of FWHM 0.6 (peak OD 1 on 0.1) on a band of FWHM 6 against the number of shots, with 2 %
    bucket noise: at the L-curve corner, by least squares and at the lam of least true error."""
    from ultrafastq.expdata.stochastic_spectroscopy import ghost_absorption, synthetic_sase
    om = np.linspace(-5.0, 5.0, 81)
    sbar = np.exp(-4 * np.log(2) * om**2 / 36.0)
    w = 0.125 * np.r_[0.5, np.ones(79), 0.5]
    f0 = 0.6
    T = np.exp(-(0.1 + 1.0 / (1 + (2 * (om - 0.3) / f0) ** 2)))
    rows = []
    for N in Ns:
        e = {"lcurve": [], "ls": [], "opt": []}
        ratio = []
        for seed in range(seeds):
            S = synthetic_sase(N, om, sbar, duration, rng=seed)
            y0 = S @ (w * T)
            y = y0 + 0.02 * y0.mean() * np.random.default_rng(1000 + seed).standard_normal(N)
            r = ghost_absorption(S, y, omega=om, n_boot=0)
            lc = r["l_curve"]
            k = int(np.argmin(np.linalg.norm(lc["solutions"] - T[None], axis=1)))
            ratio.append(float(r["lam"] / lc["lams"][k]))
            e["lcurve"].append(_stochastic_fit(om, r["absorbance"], f0))
            e["opt"].append(_stochastic_fit(om, -np.log(np.clip(lc["solutions"][k], 1e-3, None)), f0))
            r0 = ghost_absorption(S, y, omega=om, lam=0.0, n_boot=0)
            e["ls"].append(_stochastic_fit(om, -np.log(np.clip(r0["response"], 1e-3, None)), f0))
        row = {"N": int(N), "lam_ratio_median": float(np.median(ratio)), "lam_ratio_min": float(min(ratio)),
               "lam_ratio_max": float(max(ratio))}
        for name, v in e.items():
            good = np.array([x for x in v if x is not None], float)
            row[name] = {"rms": float(np.sqrt(np.mean(good**2))) if good.size else None,
                         "bias": float(np.mean(good)) if good.size else None, "failed": int(len(v) - good.size)}
        rows.append(row)
        txt = ", ".join(f"{k} {'-' if row[k]['rms'] is None else round(row[k]['rms'], 4)}" for k in ("lcurve", "ls", "opt"))
        print(f"  T = {duration:.0f}, N = {N}: width rms {txt}; lam_L/lam_opt {row['lam_ratio_median']:.2f}", flush=True)
    slopes = {}
    for name in ("lcurve", "ls", "opt"):
        pts = [(r["N"], r[name]["rms"]) for r in rows if r[name]["rms"] is not None and r[name]["failed"] == 0]
        slopes[name] = (float(np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0])
                        if len(pts) == len(rows) else None)
    spike = 4.0 * math.sqrt(2.0) * math.log(2.0) / duration
    return {"duration": duration, "spike_fwhm": spike, "line_fwhm": f0, "line_over_spike": f0 / spike, "seeds": seeds,
            "rows": rows, "slopes": slopes}


def _stochastic_checks() -> dict:
    """The numbers of the closed-form checks of record engines_stochastic, at the record's settings."""
    from ultrafastq.expdata.covariance_mapping import partial_covariance_map
    from ultrafastq.expdata.stochastic_spectroscopy import (
        ghost_absorption,
        response_matrix,
        sase_modes,
        stochastic_transfer,
        synthetic_sase,
    )
    eps = float(np.finfo(float).eps)
    om = np.linspace(-5.0, 5.0, 81)
    sbar = np.exp(-4 * np.log(2) * om**2 / 36.0)
    w = 0.125 * np.r_[0.5, np.ones(79), 0.5]

    def T(f0, depth=1.0, base=0.1):
        return np.exp(-(base + depth / (1 + (2 * (om - 0.3) / f0) ** 2)))
    out: dict = {}
    T4 = T(0.4)
    S = synthetic_sase(400, om, sbar, 40.0, rng=1)
    r = ghost_absorption(S, S @ (w * T4), omega=om, lam=0.0, n_boot=0)
    K = response_matrix(om, np.arange(-4.5, 4.51, 0.5), 1.0)
    Y = S @ (K * T4[None, :]).T
    rq = stochastic_transfer(S, Y, K, lam=0.0, n_boot=0, method="qr")
    rg = stochastic_transfer(S, Y, K, lam=0.0, n_boot=0, method="gram")
    out["exact"] = {"bucket": float(np.max(np.abs(r["response"] - T4)) / T4.max()), "bucket_bound": 100 * r["condition"] * eps,
                    "transfer_qr": float(np.max(np.abs(rq["response"] - T4)) / T4.max()),
                    "transfer_qr_bound": 100 * rq["condition"] * eps,
                    "transfer_gram": float(np.max(np.abs(rg["response"] - T4)) / T4.max()),
                    "transfer_gram_bound": 100 * rg["condition"] ** 2 * eps, "condition": float(r["condition"])}
    T2 = np.exp(-(0.1 + 1.0 / (1 + (2 * (om - 0.5) / 0.8) ** 2) + 0.5 / (1 + (2 * (om + 2.0) / 1.2) ** 2)))
    ratios = []
    for seed in range(5):
        S = synthetic_sase(1500, om, sbar, 10.0, rng=seed)
        y0 = S @ (w * T2)
        y = y0 + 0.02 * y0.mean() * np.random.default_rng(100 + seed).standard_normal(y0.size)
        rr = ghost_absorption(S, y, omega=om, n_boot=0)
        k = int(np.argmin(np.linalg.norm(rr["l_curve"]["solutions"] - T2[None], axis=1)))
        ratios.append(float(rr["lam"] / rr["l_curve"]["lams"][k]))
    out["lcurve"] = {"ratios": ratios, "max_log10": float(np.max(np.abs(np.log10(ratios)))), "n_shots": 1500,
                     "noise": 0.02, "seeds": 5}
    T6 = T(0.6)
    inten = np.random.default_rng(6).lognormal(0.0, 0.3, 600)
    S = synthetic_sase(600, om, sbar, 40.0, rng=5) * inten[:, None]
    y = S @ (w * T6) + 0.7 * (S @ (w * T6)).mean() * inten / inten.mean()
    r = ghost_absorption(S, y, omega=om, lam=0.0, nuisance=inten, intercept=True, n_boot=0)
    pc = partial_covariance_map(np.column_stack([S * w[None, :], y]), inten)
    out["pcov"] = {"error": float(np.max(np.abs(r["response"] - T6)) / T6.max()), "bound": 100 * r["condition"] * eps,
                   "unprojected": float(np.max(np.abs(ghost_absorption(S, y, omega=om, lam=0.0, intercept=True,
                                                                       n_boot=0)["response"] - T6))),
                   "map": float(np.max(np.abs(np.linalg.solve(pc[:-1, :-1], pc[:-1, -1]) - r["response"])) / T6.max())}
    wide = np.linspace(-12.0, 12.0, 481)
    sig = 5.0 / (2 * np.sqrt(2 * np.log(2)))
    mw = sase_modes(wide, np.exp(-0.5 * (wide / sig) ** 2), 20.0)
    out["sase"] = {"closed_forms": float(max(abs(mw["coherence_time"] * sig / np.sqrt(np.pi) - 1),
                                             abs(mw["modes"] / np.sqrt(1 + sig**2 * 400.0 / (2 * np.log(2))) - 1))),
                   "modes": float(mw["modes"]), "duration_over_tau_c": float(mw["duration_over_tau_c"])}
    centers = np.arange(-4.5, 4.51, 0.5)
    K = response_matrix(om, centers, 1.0)
    S = synthetic_sase(1500, om, sbar, 40.0, rng=2)
    Y0 = S @ (K * T4[None, :]).T
    Y = Y0 + 0.01 * Y0.mean() * np.random.default_rng(3).standard_normal(Y0.shape)
    r = stochastic_transfer(S, Y, K, n_boot=0)
    wr = _stochastic_fit(om, r["absorbance"], 0.4, 1.5)
    lo = _stochastic_fit(centers, -np.log(r["low_resolution"]), 1.0, 2.5)
    out["transfer"] = {"reconstructed_fwhm": None if wr is None else 0.4 * (1 + wr),
                       "low_resolution_fwhm": None if lo is None else 1.0 * (1 + lo), "true_fwhm": 0.4, "instrument_fwhm": 1.0}
    return out


def _stochastic_ata(Ns) -> dict:
    """Cells ata-ghost-local and ata-ghost-dressed (2000 shots), the same against the number of shots, and the figure."""
    from ultrafastq.atto_interferometry.transient_absorption import (
        HELIUM_SINGLET_EV,
        HeliumModel,
        dressed_kernel,
        squeezed_vacuum_amplitudes,
    )
    from ultrafastq.expdata.stochastic_spectroscopy import ata_ghost, ghost_absorption
    eps = float(np.finfo(float).eps)
    w_ir = _w(800.0)
    c, xuv, m = 14.5 * w_ir, 10.0 / AU_FS, 12
    teeth = c + (np.arange(m) - (m - 1) / 2) * 0.6 * 4 * np.log(2) / xuv
    om = np.linspace(c - 0.8 / AU_EV, c + 0.8 / AU_EV, 81)
    K = dressed_kernel(HeliumModel.build(n_max=5, l_max=2, linewidth_ev=0.05), teeth, [-2000.0, 0.0], om, omega_ir=w_ir,
                       ir_intensity=2e12, xuv_fwhm=xuv, ir_fwhm=10.0 / AU_FS, dt=1.0)
    scan, cell, fig = [], None, None
    for N in Ns:
        a = squeezed_vacuum_amplitudes(N, n_modes=m, rng=np.random.default_rng(5))
        g = ata_ghost(K, a / np.sqrt((np.abs(a) ** 2).mean()), (om[0], om[-1]), density_length=0.2, delay_indices=[0, 1])
        scan.append({"N": int(N), "deviation": [float(x) for x in g["deviation"]],
                     "nonlocality": [float(x) for x in g["nonlocality"]], "lam": [float(x) for x in g["lam"]]})
        print(f"  helium, {N} shots: deviation {g['deviation'][0]:.2e} (IR before), {g['deviation'][1]:.3e} (IR "
              f"overlapping); non-locality {g['nonlocality'][0]:.2e}, {g['nonlocality'][1]:.3e}", flush=True)
        if N != 2000:
            continue
        ident, bound = [], []
        for d in range(2):
            lam = float(g["lam"][d])
            xdy = ghost_absorption(g["incident"], g["nonlocal_bucket"][:, d], omega=g["omega"], lam=lam, prior=None,
                                   n_boot=0)["response"]
            ident.append(float(np.max(np.abs(g["transmission"][d] - g["direct_blurred"][d] - xdy))))
            bound.append(100 * eps * float(g["ghost"]["singular_values"][0]) / lam * float(np.max(np.abs(g["transmission"][d]))))
        on = g["lit"]
        dod = [float(np.max(np.abs(g["absorbance"][d][on] + np.log(g["direct_blurred"][d][on])))) for d in range(2)]
        case = {}
        for d, name in enumerate(("local", "dressed")):
            case[name] = {"deviation": float(g["deviation"][d]), "nonlocality": float(g["nonlocality"][d]),
                          "identity": ident[d], "identity_bound": bound[d], "lam": float(g["lam"][d]),
                          "corner_found": bool(g["ghost"]["l_curve"]["corner_found"][d]), "max_abs_dOD": dod[d],
                          "direct_min": float(g["direct"][d][on].min()), "delay_au": float(g["delays"][d])}
        cell = {"local": case["local"], "dressed": case["dressed"], "rank": int(g["rank"]), "n_modes": m, "n_shots": int(N),
                "tolerance": 1e-4, "lit_channels": int(on.sum()), "window_ev": [float(om[0] * AU_EV), float(om[-1] * AU_EV)],
                "tooth_fwhm_ev": float(4 * np.log(2) / xuv * AU_EV), "center_ev": float(c * AU_EV)}
        e = om[on] * AU_EV
        fig = {"energy_ev": [round(float(x), 5) for x in e]}
        for d, name in enumerate(("local", "dressed")):
            fig[name] = {k: [round(float(x), 6) for x in v[d][on]] for k, v in
                         (("ghost", g["transmission"]), ("blurred", g["direct_blurred"]), ("direct", g["direct"]))}
        fig["levels_ev"] = {"1s3p": float(HELIUM_SINGLET_EV["1s3p"])}
    return {"cells": cell, "scan": scan, "figure": fig}


def part_stochastic() -> dict:
    t0 = time.time()
    print("stochastic: closed-form checks", flush=True)
    out = {"checks": _stochastic_checks()}
    print(f"  exact {out['checks']['exact']['bucket']:.1e}, L-curve decade {out['checks']['lcurve']['max_log10']:.3f}, "
          f"partial covariance {out['checks']['pcov']['error']:.1e}, transfer FWHM "
          f"{out['checks']['transfer']['reconstructed_fwhm']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    print("stochastic: helium ghost transient absorption", flush=True)
    ata = _stochastic_ata((1000, 2000, 4000, 8000, 16000))
    out["cells"], out["helium_scan"], out["figure"] = ata["cells"], ata["scan"], ata["figure"]
    print("stochastic: width of a narrow line against the number of shots", flush=True)
    Ns = (250, 1000, 4000, 16000, 64000)
    out["width"] = {"resolved": _stochastic_width_study(40.0, Ns, 16), "spike_limited": _stochastic_width_study(10.0, Ns, 16)}
    for k, v in out["width"].items():
        print(f"  {k}: slopes " + ", ".join(f"{n} {s:.3f}" for n, s in v["slopes"].items() if s is not None), flush=True)
    return out


# ----------------------------------------------------------------------------------- adapters
def part_adapters() -> dict:
    from ultrafastq.benchmarks.independent.external_outputs import format_checks
    from ultrafastq.benchmarks.independent_codes import CODES
    print("format checks: synthetic outputs of RMT, tRecX, eTraj.jl and Luna.jl written, read back and converted", flush=True)
    r = format_checks()
    rm, tr, et, lu, rg = r["rmt"], r["trecx"], r["etraj"], r["luna"], r["registration"]
    print(f"RMT: read back within {rm['round_trip']:.1e}; harmonic amplitudes within {rm['spectrum_length']:.1e} (length) "
          f"and {rm['spectrum_velocity']:.1e} (velocity) of the closed forms", flush=True)
    print(f"tRecX: read back within {tr['round_trip']:.1e}; harmonic amplitude within {tr['dipole_spectrum']:.1e}, dP/dE "
          f"within {tr['energy_spectrum']:.1e}", flush=True)
    if r["h5py"]:
        print(f"eTraj.jl: read back within {et['round_trip']:.1e}; probability kept within {et['probability']:.1e}; stored "
              f"axis {et['axis_offset_bins']:.6f} bins below the centres at -p_max", flush=True)
        print(f"Luna.jl: read back within {lu['round_trip']:.1e}; dispersed pulse within {lu['gvd']:.1e}, Hankel pair within "
              f"{lu['radial']:.1e}", flush=True)
    print(f"registration: {rg['references']} references, {rg['files']} files, verified {rg['ok']}, changed byte found "
          f"{rg['change_found']}", flush=True)
    return {"figure": {}, "checks": r, "tolerance": 1e-12,
            "codes": {k: {"name": CODES[k].name, "reference": CODES[k].reference, "kind": CODES[k].kind}
                      for k in ("rmt", "trecx", "etraj", "luna")}}


PARTS = {"pearcey": part_pearcey, "qrs_molecular": part_qrs_molecular, "irecs": part_irecs, "source3d": part_source3d, "manybody": part_manybody, "orbits_tdse3d": part_orbits_tdse3d, "orbits_argon": part_orbits_argon, "orbits": part_orbits, "nondipole": part_nondipole, "sampling": part_sampling, "response_table": part_response_table, "sources_protocol": part_sources_protocol, "uppe": part_uppe, "thick": part_thick, "dephasing_excitonic": part_dephasing_excitonic, "stochastic": part_stochastic, "adapters": part_adapters}


def main(names):
    """Run the named parts (all by default) and write their JSON."""
    names = list(PARTS) if not names or names == ["all"] else names
    unknown = [n for n in names if n not in PARTS]
    if unknown:
        raise SystemExit(f"unknown parts {unknown}; the parts are {list(PARTS)}")
    PKG.mkdir(parents=True, exist_ok=True)
    for name in names:
        t0 = time.time()
        d = PARTS[name]()
        txt = json.dumps(d, indent=1, sort_keys=True, allow_nan=False) + "\n"
        (PKG / f"{name}.json").write_text(txt, encoding="utf-8")
        print(f"{name}: {time.time() - t0:.0f} s, {len(txt) / 1024:.0f} KiB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
