# SPDX-License-Identifier: MIT
"""Quantum-fluctuating attosecond light: the computations behind the records ``shonfeld2026`` and ``mor2026`` and the SM
section, stored in docs/data/quantum_xuv.json (and the packaged copy).

    python docs/quantum_xuv.py

* ``engine``: the grid expansion of ``semiclassical.perturbed_hhg`` against the direct periodic SFA (Kr, 800 nm,
  1e14 W/cm^2, weak fields at 0.6 and 0.4 of the driver): the error per order, its scaling with the field, the budget
  of the four terms; the stationary-phase train against the action-only grid at 1600 and 800 nm; the group delays of
  the grid's short orbits with the error-function and the tanh partitions against the orbits' recombination times.
* ``correlation``: ``atto_interferometry.correlation_interferometry`` with its defaults (Kr, 800 nm, signal 0.9 eV,
  1e9 W/cm^2 per arm): line intensities and g2, the delay scan of the even harmonics, the Pearson matrix, the joint
  suppression R(t), the convergence of the expansion; TMBSV against independent thermal arms.
* ``ata``: ``atto_interferometry.transient_absorption``: the helium model, the dressed kernel, the shot statistics of
  the BSV comb of xenon, and the analysis chain of the preprint against the true fields.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ultrafastq.atto_interferometry.correlation_interferometry import (
    AU_AS,
    CorrelationSetup,
    convergence,
    correlation_response,
    delay_oscillation,
    joint_suppression,
    line_statistics,
    simulate_shots,
)
from ultrafastq.atto_interferometry.transient_absorption import (
    HeliumModel,
    alpha_components,
    ata_shots,
    ata_statistics,
    bsv_comb,
    delay_analysis,
    dressed_kernel,
    generated_power,
    histogram_collapse,
    retrieve_generated,
    squeezed_vacuum_amplitudes,
)
from ultrafastq.semiclassical.perturbed_hhg import (
    AU_EV,
    line_amplitudes,
    orbit_response,
    periodic_response,
    periodic_sfa_lines,
    periodic_train_lines,
    response_lines,
    track_orbits,
)
from ultrafastq.semiclassical.sfa import orbit_partition

OUT = Path(__file__).resolve().parent / "data" / "quantum_xuv.json"
PKG = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "quantum_xuv.json"
IP_KR = 0.5145
E0 = float(np.sqrt(1e14 / 3.50944758e16))


def _w(nm):
    return 1239.84193 / nm / AU_EV


def part_engine() -> dict:
    w = 1.5498 / AU_EV                                      # the 800 nm driver of the records
    p = orbit_partition(w, Ip=IP_KR, E0=E0)
    kw = {"excursion_weight": p["short"], "tau_max": p["tau_max_short"]}
    ws, wi = 0.6 * w, 0.4 * w

    def errs(K, terms, amp):
        eps = np.array([[amp * np.exp(0.3j), 0.8 * amp * np.exp(-1.1j)]])
        lines = response_lines(periodic_response(E0, w, IP_KR, [ws, wi], max_order=K, terms=terms, **kw), 14.9, 19.1, names=["s", "i"])
        la = line_amplitudes(lines, [ws, wi], eps)
        ref = periodic_sfa_lines(E0, w, IP_KR, [(eps[0, 0], ws), (eps[0, 1], wi)], 5, la["q"], **kw)
        return la, np.abs(la["amplitudes"][0, 0] / ref - 1)
    out = {"setup": "Kr (Ip 0.5145 a.u.), 800 nm, 1e14 W/cm^2, weak fields 0.6 and 0.4 of the driver, five-cycle period, "
                    "error-function short-orbit partition"}
    la3, e3 = errs(3, "full", 1e-4)
    first = la3["orders"] == 1
    out["k3_first_order_max"] = float(e3[first].max())
    la2, e2a = errs(2, "full", 1e-4)
    _, e2b = errs(2, "full", 2e-4)
    f2 = np.array([g in ("s", "i") for g in la2["groups"]])
    pair = np.array([g == "pair" for g in la2["groups"]])
    out["k2_first_order"] = [float(e2a[f2].min()), float(e2a[f2].max())]
    out["k2_pair"] = [float(e2a[pair].min()), float(e2a[pair].max())]
    out["k2_scaling"] = [float((e2b[f2 | pair] / e2a[f2 | pair]).min()), float((e2b[f2 | pair] / e2a[f2 | pair]).max())]
    budget = {}
    for name, terms in (("eikonal", "eikonal"), ("action2", ("action", "action2")), ("birth_field", ("action", "birth_field")),
                        ("matrix_elements", ("action", "matrix_elements")), ("full", "full")):
        _, e = errs(2, terms, 1e-4)
        budget[name] = {"first_order": [float(e[f2].min()), float(e[f2].max())], "pair": [float(e[pair].min()), float(e[pair].max())]}
    out["budget"] = budget
    # the stationary-phase train against the action-only grid
    spa = {}
    for nm, band in ((1600.0, (40.9, 45.1)), (800.0, (14.9, 19.1))):
        ww = _w(nm) if nm != 800.0 else w
        pp = orbit_partition(ww, Ip=IP_KR, E0=E0)
        eps = np.array([1e-4 * np.exp(0.3j), 0.8e-4 * np.exp(-1.1j)])
        pr = periodic_response(E0, ww, IP_KR, [0.6 * ww, 0.4 * ww], max_order=1, terms="eikonal", excursion_weight=pp["short"],
                               tau_max=pp["tau_max_short"], pts_per_cycle=256, n_tau=2000)
        la = line_amplitudes(response_lines(pr, *band, names=["s", "i"]), [0.6 * ww, 0.4 * ww], eps[None, :], max_order=1)
        r = periodic_train_lines(orbit_response(E0, ww, IP_KR, la["q"], [0.6 * ww, 0.4 * ww]), eps, 5) / la["amplitudes"][0, 0]
        odd = np.array([g == "odd" for g in la["groups"]])
        spa[f"{nm:.0f}"] = {"up_over_omega": float(E0**2 / (4 * ww**3)), "orders": [float(x) for x in la["q"]],
                            "odd_amp": [float(np.abs(np.abs(r[odd]) - 1).min()), float(np.abs(np.abs(r[odd]) - 1).max())],
                            "odd_phase": float(np.abs(np.angle(r[odd])).max()),
                            "side_ratio": [float(np.abs(r[~odd]).min()), float(np.abs(r[~odd]).max())],
                            "side_phase": float(np.abs(np.angle(r[~odd])).max())}
    out["spa"] = spa
    # the partitions: grid group delays against the orbits' recombination times (1200 nm)
    w12 = _w(1200.0)
    T2 = np.pi / w12
    orders = [26, 32, 38]
    trec = np.array([o["t_rec"].real for o in track_orbits(E0, w12, IP_KR, orders, "short")])
    part = {}
    for name, pp in (("erf", orbit_partition(w12, Ip=IP_KR, E0=E0)), ("tanh", orbit_partition(w12))):
        pr = periodic_response(E0, w12, IP_KR, [0.3 * w12], max_order=0, excursion_weight=pp["short"],
                               tau_max=pp.get("tau_max_short"), pts_per_cycle=512, n_tau=2400)
        c = {ln["n"]: ln["coef"] for ln in response_lines(pr, 20.0, 45.0)}
        gd = np.array([np.angle(c[n + 1] / c[n - 1]) / (2 * w12) for n in orders])
        miss = np.abs(np.mod(gd - trec + T2 / 2, T2) - T2 / 2) * AU_AS
        part[name] = {"miss_as": [float(x) for x in miss], "width_T": float(pp.get("width", 0.03))}
    out["partition"] = {"orders": orders, **part}
    return out


def part_correlation() -> dict:
    setup = CorrelationSetup()
    resp = correlation_response(setup)
    out = {"setup": {"intensity": setup.intensity, "wavelength_nm": setup.wavelength_nm, "Ip": setup.ionization_potential,
                     "signal_ev": setup.signal_ev, "idler_ev": setup.idler, "bsv_intensity": setup.bsv_intensity,
                     "max_order": setup.max_order, "q_range": list(setup.q_range)}}
    stats = {}
    for corr in (True, False):
        sh = simulate_shots(resp, 20000, correlated=corr, rng=np.random.default_rng(21))
        st = line_statistics(sh["intensities"][:, 0, :])
        g = sh["bins"]["groups"]
        idx = {k: [j for j, x in enumerate(g) if (x.startswith(k) if k in ("s", "i") else x == k)] for k in ("s", "i", "odd", "even")}
        P = st["pearson"]
        stats["tmbsv" if corr else "independent"] = {
            "g2": {k: [float(st["g2"][v].min()), float(st["g2"][v].max())] for k, v in idx.items()},
            "pearson_si": float(P[np.ix_(idx["s"], idx["i"])].mean()), "pearson_s_odd": float(P[np.ix_(idx["s"], idx["odd"])].mean()),
            "pearson_s_even": float(P[np.ix_(idx["s"], idx["even"])].mean()),
            "first_over_odd": float(np.median(st["mean"][idx["s"] + idx["i"]]) / np.median(st["mean"][idx["odd"]]))}
    out["statistics"] = stats
    w = resp["omega"]
    wsum = resp["weak_omegas"][0] + resp["weak_omegas"][1]
    delays = np.linspace(0, 2 * np.pi / w, 32, endpoint=False)
    scan = {}
    for corr in (True, False):
        sh = simulate_shots(resp, 4000, delays=delays, correlated=corr, rng=np.random.default_rng(22))
        mean = sh["intensities"].mean(axis=0)
        osc = delay_oscillation(delays, mean, 2 * wsum)
        g = sh["bins"]["groups"]
        ev = [j for j, x in enumerate(g) if x == "even"]
        fo = [j for j, x in enumerate(g) if x in ("s+", "s-", "i+", "i-")]
        k16 = [j for j in ev if abs(sh["bins"]["centers"][j] - 16) < 1e-9][0]
        scan["tmbsv" if corr else "independent"] = {
            "even_visibility": [float(osc["visibility"][ev].min()), float(osc["visibility"][ev].max())],
            "first_order_visibility_max": float(osc["visibility"][fo].max()),
            "h16": [float(x) for x in mean[:, k16] / mean[:, k16].mean()]}
    out["delay_scan"] = {"delays_fs": [float(x) for x in delays * 0.02418884326585747], **scan}
    T = 2 * np.pi / w
    t = np.linspace(-T / 2, T / 2, 801)
    js = {}
    for corr in (True, False):
        r = joint_suppression(resp, simulate_shots(resp, 4000, correlated=corr, keep_amplitudes=True, rng=np.random.default_rng(23)), t)
        js["tmbsv" if corr else "independent"] = {"R": [float(x) for x in r["R"]], "R_min": r["R_min"], "R_max": r["R_max"],
                                                  "joint_ratio": r["joint"]["ratio"], "signal_ratio": r["signal"]["ratio"]}
    out["joint"] = {"t_as": [float(x) for x in t * AU_AS], **js}
    cv = convergence(setup, 2000)
    out["convergence"] = {"mean_change": float(cv["mean_change"].max()), "g2_change": float(cv["g2_change"].max()),
                          "p99_change": float(cv["p99_change"].max())}
    cv2 = convergence(replace(setup, bsv_intensity=2e9), 2000)
    out["convergence_2e9"] = {"mean_change": float(cv2["mean_change"].max()), "g2_change": float(cv2["g2_change"].max()),
                              "p99_change": float(cv2["p99_change"].max())}
    return out


def part_ata() -> dict:
    he = HeliumModel.build(n_max=7, l_max=2)
    f = he.oscillator_strengths()
    w_ir = 1.5498 / AU_EV
    out = {"f": {k: float(v) for k, v in f.items()},
           "sae_max_level_error_ev": float(np.max(np.abs((he.sae_energies - he.sae_energies[0]) * AU_EV - he.energies * AU_EV)[1:]))}
    qs = np.array([12.5, 13.0, 13.5, 14.5, 15.0, 16.5, 18.5])
    P2 = np.pi / w_ir
    delays = np.linspace(-3.0 * P2, 3.0 * P2, 120, endpoint=False)
    omega = np.linspace(19.0, 29.5, 421) / AU_EV
    t0 = time.time()
    K = dressed_kernel(he, qs * w_ir, delays, omega, omega_ir=w_ir, ir_intensity=2e12)
    out["kernel_s"] = round(time.time() - t0, 1)
    comb = bsv_comb(teeth=qs)
    a = comb["amplitudes"](squeezed_vacuum_amplitudes(3000, rng=np.random.default_rng(24))[:, 0])
    m = (np.abs(a) ** 2).mean(axis=0)
    out["teeth"] = {f"{q:g}": {"group": g, "intensity": float(x / m.max())} for q, g, x in zip(qs, comb["groups"], m)}
    a = a / np.sqrt(m.max())
    st = ata_statistics(K, a, density_length=0.2)
    om = omega * AU_EV
    res = {}
    for q in (12.5, 13.5, 14.5, 15.0, 16.5, 18.5):
        win = np.abs(om - q * w_ir * AU_EV) < 0.06
        mm, cvv = np.abs(st["mean_mean"][:, win]).mean(), np.abs(st["covariance"][:, win]).mean()
        da = delay_analysis(delays, st["mean_I"][:, win], w_ir)
        ret = retrieve_generated(da["DC"], da["A"])
        comps = alpha_components(st["alpha"][:, win], delays, w_ir)
        gp = generated_power(st["input"][0, win], comps)
        mid = slice(30, 90)
        r_eff = ret["mean_gen_sq"][mid].mean(axis=0) / gp["effective"]
        r_tot = ret["mean_gen_sq"][mid].mean(axis=0) / gp["total"]
        res[f"{q:g}"] = {"covariance_share": float(cvv / (mm + cvv)), "alpha_residual": float(st["alpha_residual"][:, win].max()),
                         "oscillation": float((da["A"] / da["DC"])[mid].mean()),
                         "retrieved_over_effective": [float(r_eff.min()), float(r_eff.max())],
                         "retrieved_over_total": [float(r_tot.min()), float(r_tot.max())],
                         "minus_over_plus": [float(np.abs(comps[-2] / comps[2]).min()), float(np.abs(comps[-2] / comps[2]).max())]}
    out["windows"] = res
    k0 = int(np.argmin(np.abs(om - 14.5 * w_ir * AU_EV)))
    shc = ata_shots(K, a, density_length=0.2, delay_indices=range(0, 120, 10))
    hc = histogram_collapse(shc["I"][:, :, k0])
    out["collapse"] = {"ks_max": hc["ks_max"], "g2": [float(hc["g2"].min()), float(hc["g2"].max())]}
    win = np.abs(om - 14.5 * w_ir * AU_EV) < 0.06
    out["h145_scan"] = {"delays_fs": [float(x) for x in delays * 0.02418884326585747],
                        "mean_I": [float(x) for x in st["mean_I"][:, k0] / st["input"][0, k0]],
                        "covariance": [float(x) for x in st["covariance"][:, k0] / st["input"][0, k0]]}
    win2 = np.abs(om - 14.5 * w_ir * AU_EV) < 0.12
    da = delay_analysis(delays, st["mean_I"][:, win2], w_ir)
    ret = retrieve_generated(da["DC"], da["A"])
    comps = alpha_components(st["alpha"][:, win2], delays, w_ir)
    gp = generated_power(st["input"][0, win2], comps)
    out["h145_window"] = {"omega_ev": [float(x) for x in om[win2]], "retrieved": [float(x) for x in ret["mean_gen_sq"][30:90].mean(axis=0)],
                          "effective": [float(x) for x in gp["effective"]], "total": [float(x) for x in gp["total"]],
                          "input": [float(x) for x in st["input"][0, win2]]}
    return out


def main(parts):
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, fn in (("engine", part_engine), ("correlation", part_correlation), ("ata", part_ata)):
        if name in parts or "all" in parts:
            t0 = time.time()
            data[name] = fn()
            data[name]["runtime_s"] = round(time.time() - t0, 1)
            print(name, data[name]["runtime_s"], "s", flush=True)
    data["note"] = "docs/quantum_xuv.py; records shonfeld2026 and mor2026"
    txt = json.dumps(data, indent=1, sort_keys=True) + "\n"
    OUT.write_text(txt)
    PKG.write_text(txt)


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
