# SPDX-License-Identifier: MIT
"""The positive-P route with the minimal diffusion gauge: the computations behind the record ``positive_p_gauge`` and
the SM, stored in docs/data/positive_p_gauge.json.

    python docs/positive_p_gauge.py [cf|resolution|compare|r64|r64full|depletion|all]

* ``cf``: closed forms.  The bilinear functional F = exp(kappa (alpha^2 - beta^2)) of single-mode squeezed vacuum has
  the normally ordered average <:exp(kappa (a^2 - a^dag^2)):> = (1 - 4 kappa^2 nbar)^(-1/2) (Gaussian integral; any
  route that has the average gives it).  In the minimal gauge its growth exponent is c = 2 kappa sqrt(nbar), in the
  canonical gauge about sqrt(2) c: at c = 0.8 the minimal quadrature converges to the exact value and the canonical one
  does not (no average exists in that gauge).  The split-P route (real fields only) has the minimal gauge's domain.
* ``resolution``: why the averages of the functional of the normal-order correction runs do not converge by quadrature, and the cure.  On
  the real section (the classical fields of the anti-squeezed quadrature, peak field 0.05 xi), the full-kernel SFA
  intensity of an 8-cycle pulse oscillates about 25 times per unit of the noise xi at xi >= 3 (the multi-cycle returns,
  phases U_p tau over up to 8 cycles), so even the trapezoid rule with spacing 0.0125 changes H11 by 1 %; with the
  excursion window of one cycle (``sfa_dipole_response(excursion_max=1)``, the first return) the integrand is smooth
  and the trapezoid rule converges to 1e-9 at spacing 0.02.
* ``compare``: the comparison of the two routes, positive-P (minimal gauge, continued kernel, complex fields; trapezoid rule of
  801 nodes on [-8, 8] along the anti-squeezed noise, 8 Gauss-Hermite nodes along the other) against the split-P route
  (real fields only, ``sfa_dipole_response``: the same trapezoid nodes along the anti-squeezed quadrature, the
  continued Gaussian moments along the squeezed one from 15 Chebyshev nodes), 4 cycles, 120 points per cycle, the
  one-cycle window, H3-H9, nbar = 16, 64, 256, 1024.  (The Wigner + Moyal route does not converge for this
  functional: at nbar = 256 its next Moyal term exceeded the sum of the corrections at H5, ratio 3.1; kept in
  ``wigner_moyal_n256``.)
* ``r64``: the setup of the normal-order correction runs (hydrogen SFA without depletion, 800 nm, 8 cycles, 200 points per cycle, normally
  ordered mean peak field 0.05 a.u., single-mode squeezed vacuum, H3-H11) with the one-cycle window: the minimal-gauge
  quadrature (801 x 8 nodes, certificate 401 x 6) and Monte Carlo in both gauges (400 draws) at nbar = 16, 64, 256,
  1024, with the growth exponents of the draws.
* ``r64full``: the functional of those runs (full kernel): Monte Carlo in both gauges at nbar = 16 and 64 (200 draws), the
  verdicts of the route's diagnostics.
* ``depletion``: ``compare``'s setup with depletion.  The cycle-averaged ADK rate
  in the envelope intensity (``sfa.ground_state_survival(rate_model="adk_cycle")``) against the instantaneous rate
  (the ionization of single pulses); its continuation to the positive-P fields on the real section; the positive-P
  quadrature with the continued depletion at nbar = 256 (the nodes whose alpha beta lies on the negative real axis meet
  the rate's essential singularity at zero intensity, so the average does not exist and the route reports it); and the
  split-P route (real fields) with both depletion models at nbar = 256 and 1024, the normally ordered averages with
  depletion of a driver without a positive P function.

The positive-P functional is ``qo_core.adapters.sfa_positive_p_functional`` (the continued harmonic intensity
D(q w) D(-q w) of ``semiclassical.sfa_complex``; on the real section the SFA spectrum of ``sfa_dipole_response`` at the
same bins, to 4e-13 with the window)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from ultrafastq.phasespace import squeezed_vacuum, squeezing_for_nbar
from ultrafastq.qhhg.routes import run_route
from ultrafastq.qo_core import FieldMap
from ultrafastq.qo_core.adapters import SFAResponse, sfa_positive_p_functional

OUT = Path(__file__).resolve().parent / "data" / "positive_p_gauge.json"
PKG = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "positive_p_gauge.json"
W0, IP, ECL = 0.057, 0.5, 0.05
NODES, COARSE = (801, 8), (401, 6)
RULE = ("trapezoid", "gauss-hermite")


def _field_map(nbar: float, n_cycles: float) -> FieldMap:
    T = n_cycles * 2 * np.pi / W0

    def env(t):
        return np.sin(np.pi * np.clip(np.asarray(t, float) / T, 0, 1)) ** 2
    return FieldMap(W0, T, (env,), (ECL / (2 * np.sqrt(nbar)),), 0.0)


def _setup(nbar, n_cycles, ppc, orders, window):
    fm = _field_map(nbar, n_cycles)
    st = squeezed_vacuum(squeezing_for_nbar(nbar), field_map=fm)
    F = sfa_positive_p_functional(fm, IP, W0, orders, n_cycles=n_cycles, pts_per_cycle=ppc, excursion_max=window,
                                  backend="numba")
    return fm, st, F


def _real_model(n_cycles, ppc, orders, window):
    """The real-field SFA (``sfa_dipole_response`` through the response-model interface) and the spectrum bins of
    ``orders`` (those of the continued functional)."""
    m = SFAResponse(IP, W0, depletion=False, n_cycles=n_cycles, pts_per_cycle=ppc)
    if window is not None:
        m.medium_kwargs["excursion_max"] = window
    n_t = int(n_cycles * ppc)
    dt = n_cycles * 2 * np.pi / W0 / (n_t - 1)
    h = np.fft.rfftfreq(n_t, dt) * 2 * np.pi / W0
    return m, [int(i) for i in np.clip(np.searchsorted(h, orders), 0, h.size - 1)]


def part_cf() -> dict:
    out = {}
    nbar = 4.0
    st = squeezed_vacuum(squeezing_for_nbar(nbar))
    for c in (0.3, 0.8, 1.2):
        kappa = c / (2 * np.sqrt(nbar))

        def F(a, b, kappa=kappa):
            a = np.asarray(a, complex).reshape(np.shape(a)[0], -1)
            b = np.asarray(b, complex).reshape(a.shape)
            with np.errstate(over="ignore", invalid="ignore"):
                return np.exp(kappa * (a[:, :1] ** 2 - b[:, :1] ** 2))
        F.capabilities = frozenset({"complex_field"})

        def G(a, kappa=kappa):
            a = np.asarray(a, complex).reshape(np.shape(a)[0], -1)
            with np.errstate(over="ignore", invalid="ignore"):
                return np.exp(kappa * (a[:, :1] ** 2 - np.conj(a[:, :1]) ** 2))
        exact = (1 - c * c) ** -0.5 if c < 1 else float("inf")
        row = {"c_minimal": c, "exact": exact}
        for gauge, npd in (("minimal", 40), ("canonical", 14)):
            r = run_route("positive-p", F, st, method="quadrature", n_per_dim=npd, gauge=gauge, tol=1e-6)
            row[gauge] = {"value": float(r.value[0]), "coarse": float(r.corrections["coarse_value"][0]),
                          "converged": bool(r.validity.diagnostics["quadrature_change"][2]), "verdict": r.validity.verdict,
                          "n_per_dim": npd}
        r = run_route("split-p", G, st, n_per_dim=40, n_series=15, radius=2.5, tol=1e-6)
        row["split_p"] = {"value": float(r.value[0]), "series_truncation": float(r.validity.diagnostics["series_truncation"][0]),
                          "verdict": r.validity.verdict, "n_per_dim": 40, "n_series": 15}
        out[f"c={c}"] = row
        print("cf", c, row, flush=True)
    return out


def _trapezoid_scan(F, st, xs) -> np.ndarray:
    mean, L = st.positive_p_factor("minimal")
    Z = mean + np.column_stack([xs, np.zeros_like(xs)]) @ L.T
    return np.real(F(Z[:, :1], np.conj(Z[:, :1])))


def part_resolution() -> dict:
    out = {}
    orders, nc, ppc, nbar = (3, 5, 7, 9, 11), 8.0, 200, 256.0
    for name, window, step in (("full kernel", None, 0.0125), ("one-cycle window", 1.0, 0.01)):
        fm, st, F = _setup(nbar, nc, ppc, orders, window)
        xs = np.arange(0.0, 8.0 + step / 2, step)
        t0 = time.time()
        f = _trapezoid_scan(F, st, xs)
        phi = np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi)
        rows = []
        for k in (1, 2, 4, 8, 16, 32):
            x, ff, p = xs[::k], f[::k], phi[::k]
            h = x[1] - x[0]
            rows.append({"spacing": float(h), "average": (h * (ff[0] * p[0] + 2 * (ff[1:] * p[1:, None]).sum(0))).tolist()})
        extrema = [[int(np.sum(np.diff(np.sign(np.diff(f[(xs >= k) & (xs < k + 1), j]))) != 0)) for k in range(8)]
                   for j in range(len(orders))]
        out[name] = {"window_cycles": window, "orders": list(orders), "nbar": nbar, "trapezoid": rows,
                     "extrema_per_unit_xi": extrema, "runtime_s": round(time.time() - t0, 1)}
        print("resolution", name, rows[0]["average"], rows[1]["average"], extrema[3], flush=True)
    return out


def part_compare() -> dict:
    out = {}
    orders, nc, ppc, window = (3, 5, 7, 9), 4.0, 120, 1.0
    model, bins = _real_model(nc, ppc, orders, window)
    for nbar in (16.0, 64.0, 256.0, 1024.0):
        fm, st, F = _setup(nbar, nc, ppc, orders, window)
        t0 = time.time()
        pp = run_route("positive-p", F, st, method="quadrature", n_per_dim=NODES, gauge="minimal", rule=RULE, tol=1e-4)
        t1 = time.time()
        sp = run_route("split-p", model, st, "spectrum", n_per_dim=NODES[0], rule="trapezoid", n_series=15, radius=2.5,
                       select=bins, tol=1e-4)
        t2 = time.time()
        pp_err = np.abs(pp.value - pp.corrections["coarse_value"])
        sp_err = np.abs(sp.value - sp.corrections["coarse_value"]) + np.asarray(sp.corrections["series_truncation"])
        diff = pp.value - sp.value
        out[f"{nbar:g}"] = {"nbar": nbar, "orders": list(orders), "window_cycles": window,
                            "positive_p": pp.value.tolist(), "positive_p_error": pp_err.tolist(),
                            "positive_p_imaginary": np.asarray(pp.corrections["imaginary_part"]).tolist(),
                            "positive_p_verdict": pp.validity.verdict,
                            "positive_p_change": float(pp.validity.diagnostics["quadrature_change"][0]),
                            "split_p": sp.value.tolist(), "split_p_error": sp_err.tolist(), "split_p_verdict": sp.validity.verdict,
                            "split_p_quadrature_change": float(sp.validity.diagnostics["quadrature_change"][0]),
                            "split_p_series_truncation": float(sp.validity.diagnostics["series_truncation"][0]),
                            "anti_squeezed_only": np.asarray(sp.corrections["positive_directions_only"]).tolist(),
                            "relative_difference": (diff / sp.value).tolist(),
                            "pull": (diff / np.sqrt(pp_err**2 + sp_err**2 + 1e-300)).tolist(),
                            "normal_order_shift": ((sp.value - np.asarray(sp.corrections["positive_directions_only"]))
                                                   / sp.value).tolist(),
                            "nodes": {"positive_p": list(NODES), "coarse": list(COARSE), "rule": list(RULE),
                                      "split_p": [NODES[0], 15]},
                            "evaluations": {"positive_p": pp.provenance["n_evaluations"], "split_p": sp.provenance["n_evaluations"]},
                            "runtime_s": {"positive_p": round(t1 - t0, 1), "split_p": round(t2 - t1, 1)}}
        print("compare", nbar, {k: out[f"{nbar:g}"][k] for k in ("relative_difference", "positive_p_verdict", "split_p_verdict",
                                                                 "positive_p_change", "split_p_series_truncation", "runtime_s")},
              flush=True)
    return out


def _mc_row(r) -> dict:
    vals = r.extra["samples"]
    g = r.extra.get("growth") or {}
    return {"value": np.asarray(r.value).tolist(), "standard_error": np.asarray(r.corrections["standard_error_real"]).tolist(),
            "verdict": r.validity.verdict, "finite_samples": int(r.validity.diagnostics["finite_samples"][0]),
            "tail_index": float(r.validity.diagnostics["tail_index"][0]),
            "max_abs_sample": float(np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else float("inf"),
            "growth_exponent": g.get("g_max"), "growth_verdict": g.get("verdict")}


def part_r64(window=1.0, nbars=(16.0, 64.0, 256.0, 1024.0), n_mc=400, quadrature=True) -> dict:
    out = {}
    orders, nc, ppc = (3, 5, 7, 9, 11), 8.0, 200
    for nbar in nbars:
        fm, st, F = _setup(nbar, nc, ppc, orders, window)
        row = {"nbar": nbar, "orders": list(orders), "window_cycles": window}
        if quadrature:
            t0 = time.time()
            r = run_route("positive-p", F, st, method="quadrature", n_per_dim=NODES, gauge="minimal", rule=RULE, tol=1e-4)
            row["minimal_quadrature"] = {"value": r.value.tolist(), "coarse": r.corrections["coarse_value"].tolist(),
                                         "imaginary": np.asarray(r.corrections["imaginary_part"]).tolist(),
                                         "change": float(r.validity.diagnostics["quadrature_change"][0]),
                                         "verdict": r.validity.verdict, "nodes": list(NODES), "coarse_nodes": list(COARSE),
                                         "rule": list(RULE), "evaluations": r.provenance["n_evaluations"],
                                         "runtime_s": round(time.time() - t0, 1)}
        for gauge in ("minimal", "canonical"):
            t0 = time.time()
            r = run_route("positive-p", F, st, method="mc", n=n_mc, gauge=gauge, rng=np.random.default_rng(64), n_check=0)
            row[f"{gauge}_mc"] = {**_mc_row(r), "n": n_mc, "runtime_s": round(time.time() - t0, 1)}
        out[f"{nbar:g}"] = row
        print("r64", window, nbar, {k: (v["verdict"] if isinstance(v, dict) and "verdict" in v else None) for k, v in row.items()},
              row.get("minimal_quadrature", {}).get("value"), row["minimal_mc"]["value"], row["canonical_mc"]["max_abs_sample"], flush=True)
    return out


def part_depletion() -> dict:
    from ultrafastq.semiclassical.sfa import ground_state_survival
    out = {}
    orders, nc, ppc, window = (3, 5, 7, 9), 4.0, 120, 1.0
    T = nc * 2 * np.pi / W0
    t = np.linspace(0.0, T, 4801)
    env = np.sin(np.pi * t / T) ** 2
    rows = []
    for F0 in (0.05, 0.08, 0.12):
        E = F0 * env * np.cos(W0 * t)
        a = ground_state_survival(t, E, IP, "adk", W0)["ionization_fraction"]
        b = ground_state_survival(t, E, IP, "adk_cycle", W0)["ionization_fraction"]
        rows.append({"peak_field": F0, "ionized_instantaneous": a, "ionized_cycle_averaged": b})
    out["ionization"] = rows
    # the continued functional on the real section against the real SFA with the same depletion
    fm, st, F = _setup(256.0, nc, ppc, orders, window)
    Fd = sfa_positive_p_functional(fm, IP, W0, orders, n_cycles=nc, pts_per_cycle=ppc, excursion_max=window,
                                   backend="numba", depletion="adk_cycle")
    m = SFAResponse(IP, W0, depletion=True, rate_model="adk_cycle", n_cycles=nc, pts_per_cycle=ppc)
    m.medium_kwargs["excursion_max"] = window
    from ultrafastq.qo_core.adapters import amplitude_functional
    _, bins = _real_model(nc, ppc, orders, window)
    G = amplitude_functional(m, fm, "spectrum", select=bins)
    a = np.array([[16.0 * 1.3 * np.exp(0.2j)], [16.0 * 0.4], [16.0 * 2.1 * np.exp(-0.7j)]])
    out["real_section_relative_difference"] = float(np.max(np.abs(np.asarray(Fd(a, np.conj(a))) / np.asarray(G(a)) - 1)))
    # the positive-P quadrature with the continued depletion: the nodes on the branch cut
    t0 = time.time()
    with np.errstate(over="ignore", invalid="ignore"):
        pp = run_route("positive-p", Fd, st, method="quadrature", n_per_dim=NODES, gauge="minimal", rule=RULE, tol=1e-4)
    aa, bb, w, _x = st.positive_p_quadrature(NODES, "minimal", RULE, 8.0)
    from ultrafastq.semiclassical.sfa_complex import continued_survival
    tt = np.linspace(0.0, T, int(nc * ppc))
    on_cut = [k for k in range(len(aa)) if abs(abs(np.angle(aa[k, 0] * bb[k, 0])) - np.pi) < 1e-9]
    with np.errstate(over="ignore", invalid="ignore"):
        blow = [k for k in on_cut if not np.all(np.abs(continued_survival(tt, np.asarray(fm.complex_field_fn(aa[k], bb[k])(tt), complex),
                                                                              IP)) < 1e3)]
    out["positive_p_continued_depletion_256"] = {
        "verdict": pp.validity.verdict, "finite": bool(np.all(np.isfinite(pp.value))), "n_nodes": int(len(aa)),
        "nodes_on_the_cut": len(on_cut), "nodes_overflowing": len(blow),
        "weight_on_the_cut": float(np.sum(np.asarray(w)[on_cut])), "runtime_s": round(time.time() - t0, 1)}
    print("positive-P with continued depletion", out["positive_p_continued_depletion_256"], flush=True)
    # split-P with depletion (real fields)
    for nbar in (256.0, 1024.0):
        fm, st, _ = _setup(nbar, nc, ppc, orders, window)
        row = {}
        for name, dep, rm in (("none", False, "adk"), ("adk", True, "adk"), ("adk_cycle", True, "adk_cycle")):
            mm = SFAResponse(IP, W0, depletion=dep, rate_model=rm, n_cycles=nc, pts_per_cycle=ppc)
            mm.medium_kwargs["excursion_max"] = window
            sp = run_route("split-p", mm, st, "spectrum", n_per_dim=NODES[0], rule="trapezoid", n_series=15, radius=2.5,
                           select=bins, tol=1e-4)
            row[name] = {"value": sp.value.tolist(), "verdict": sp.validity.verdict,
                         "quadrature_change": float(sp.validity.diagnostics["quadrature_change"][0]),
                         "series_truncation": float(sp.validity.diagnostics["series_truncation"][0])}
        out[f"split_p_{nbar:g}"] = row
        print("split-P", nbar, {k: (v["verdict"], v["value"]) for k, v in row.items()}, flush=True)
    out["orders"] = list(orders)
    out["setup"] = {"n_cycles": nc, "pts_per_cycle": ppc, "window_cycles": window, "peak_field_normal_ordered": ECL}
    return out


def main(which: str = "all") -> None:
    data = {}
    if which in ("cf", "all"):
        data["cf"] = part_cf()
    if which in ("resolution", "all"):
        data["resolution"] = part_resolution()
    if which in ("compare", "all"):
        data["compare"] = part_compare()
    if which in ("r64", "all"):
        data["r64"] = part_r64()
    if which in ("r64full", "all"):
        data["r64_full_kernel"] = part_r64(window=None, nbars=(16.0, 64.0), n_mc=200, quadrature=False)
    if which in ("depletion", "all"):
        data["depletion"] = part_depletion()
    _written = set(data)
    data["setup"] = {"omega": W0, "Ip": IP, "peak_field_normal_ordered": ECL, "state": "single-mode squeezed vacuum (theta = pi)",
                     "functional": "continued SFA without depletion, D(q w) D(-q w)", "nodes": list(NODES), "coarse": list(COARSE),
                     "rule": list(RULE), "span": 8.0}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fresh = json.loads(OUT.read_text()) if OUT.exists() else {}     # other parts may have been written meanwhile
    fresh.update({k: v for k, v in data.items() if k == "setup" or k in _written})
    OUT.write_text(json.dumps(fresh, indent=1))
    PKG.write_text(json.dumps(fresh, indent=1))                     # the copy the record reads in an installed package
    print("wrote", OUT, PKG)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
