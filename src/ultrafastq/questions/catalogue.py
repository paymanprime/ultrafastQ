# SPDX-License-Identifier: MIT
"""Five questions of the catalogue, each on an engine that a validation record checks:

| question | direction | engine | value |
|---|---|---|---|
| ``photoelectron_spectrum`` | photoelectrons | ``strong_field.photoelectron_ensemble`` | the end of the ensemble photoelectron spectrum along the axis (Up of the mean field) |
| ``electron_number_statistics`` | photoelectrons | ``strong_field.tip_statistics`` | the electron-number g2 of a metal tip |
| ``solid_harmonic_yield`` | solids | ``solids.clamp.bsv_ensemble`` | the ensemble yield of a harmonic over the coherent yield at the same mean intensity |
| ``harmonic_modes`` | collective | ``propagation.schmidt_modes`` | the Schmidt number of a harmonic's emitted field |
| ``certification_budget`` | metrology | ``casestudies.certification_criterion`` | the events needed to certify a variance reduction |

Every answer carries its route's validity report (``questions.core``); the routes are registered at the end of the
module.
"""
from __future__ import annotations

import json
import math
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..scenario import Param
from ..uq import Contribution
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

__all__ = ["CATALOGUE_QUESTIONS"]

_AU_I = 3.50944758e16
_DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "data"


def _cert(parameter, schedule, values, tol, note=""):
    ok = len(values) >= 2 and abs(values[-1] - values[-2]) <= tol
    return Certificate(parameter, tuple(schedule), tuple(float(x) for x in values), float(tol), bool(ok), note)


def _interval(value, lo, hi, coverage, what):
    if not (np.isfinite(value) and np.isfinite(lo) and np.isfinite(hi)):
        return ()
    return (Contribution("shot sampling", "statistical", max(value - lo, 0.0), max(hi - value, 0.0),
                         note=f"central {100 * coverage:.0f} % bootstrap interval of {what} over resampled shots"),)


# -------------------------------------------------------------------------------------------- photoelectrons
_CORES = ("zero_range", "yukawa", "tong_lin")


def _pe_core(sc, name):
    if name == "zero_range":
        return "zero_range"
    if name == "yukawa":
        return None
    from ..tdse3d import TongLin
    if sc.target.species == "H":
        raise QuestionNotApplicable("hydrogen has no Tong-Lin core: use the Yukawa or zero-range core")
    return TongLin(sc.target.species)


def _strongest_shot(sc, tail: float = 1e-5) -> float:
    """A strong shot in units of the mean intensity: the 1 - ``tail`` quantile of a Gamma law (BSV, thermal light), the
    mean for a coherent driver, nine times it for other drivers (squeezed light, two colours)."""
    d = sc.driver
    if d.kind in ("bsv", "thermal"):
        from ..ensembles.estimators import GammaIntensityLaw
        return float(GammaIntensityLaw(1.0, intensity_law_modes(sc)).ppf(1.0 - float(tail)))
    return 1.0 if d.kind == "coherent" else 9.0


def _pe_grid(sc, v, extend: float = 1.0):
    """The energy grid (a.u.): ``de_photons`` photon energies apart, to ``e_max_up`` Up of the mean field or, by
    default, to 1.25 times the orbit model's end of the shot at the 1 - 1e-3 quantile (``strong_field.electron_clamp``),
    times ``extend`` (the answer extends the grid while the ensemble's end is not read below 95 % of its top)."""
    d = sc.driver
    if v["e_max_up"] is not None:
        e_top = float(v["e_max_up"]) * d.ponderomotive_au
    else:
        from ..strong_field.electron_clamp import cutoff_orbits, single_shot_end
        rate = sc.target.param("rate_model") if sc.target.model == "sfa" else "adk"
        e_top = 1.25 * single_shot_end(cutoff_orbits(d.omega_au, d.n_cycles, 400), _strongest_shot(sc, 1e-3) * d.mean_intensity_wcm2,
                                       sc.target.ionization_potential, rate_model=rate)
    de = float(v["de_photons"]) * d.omega_au
    return np.arange(de, float(extend) * e_top + 0.5 * de, de)


def _pe_points(sc, v, e_max):
    """Points per cycle that keep the strongest shot alias-free up to the top of the energy grid, within
    ``max_pts_per_cycle``."""
    from ..semiclassical.sfa_photoelectrons import alias_free_points
    d = sc.driver
    A_max = math.sqrt(_strongest_shot(sc) * d.mean_intensity_wcm2 / _AU_I) / d.omega_au
    T = d.n_cycles * 2 * math.pi / d.omega_au
    need = alias_free_points(T, A_max, sc.target.ionization_potential, float(e_max)) / d.n_cycles
    return int(min(max(200, math.ceil(need / 20.0) * 20), int(v["max_pts_per_cycle"])))


def _pe_answer(sc, v, route, model, n_samples=None):
    """The answer on the default grid, extended 1.5-fold (twice at most) while the end is not read below 95 % of its top;
    a grid stated by ``e_max_up`` is not extended."""
    ext, history = 1.0, []
    while True:
        parts = _pe_once(sc, v, route, model, n_samples, ext)
        top = parts["provenance"]["e_top_up"]
        history.append((round(top, 2), parts["value"]))
        if v["e_max_up"] is not None or (np.isfinite(parts["value"]) and parts["value"] < 0.95 * top) or len(history) == 3:
            parts["provenance"]["grid_history"] = history
            return parts
        ext *= 1.5


def _pe_once(sc, v, route, model, n_samples, extend):
    from ..qo_core.adapters import PhotoelectronResponse
    from ..semiclassical.sfa_photoelectrons import SFAAliasWarning
    from ..strong_field.electron_clamp import comb_average, end_half, falling_envelope
    from ..strong_field.photoelectron_spectra import photoelectron_ensemble
    d = sc.driver
    Up, w = d.ponderomotive_au, d.omega_au
    en = _pe_grid(sc, v, extend)
    ppc = int(v["pts_per_cycle"]) if v["pts_per_cycle"] is not None else _pe_points(sc, v, en[-1])
    if model == "atom/sfa":
        rate = sc.target.param("rate_model") if sc.target.param("depletion") else None
        resp = PhotoelectronResponse(w, en, (0.0, math.pi), Ip=sc.target.ionization_potential, n_cycles=d.n_cycles, pts_per_cycle=ppc,
                                     rate_model=rate, core=_pe_core(sc, v["core"]))
    else:
        resp = PhotoelectronResponse(w, en, (0.0, math.pi), Ip=sc.target.ionization_potential, n_cycles=d.n_cycles, pts_per_cycle=ppc,
                                     medium=sc.target.build())
    n = int(n_samples or v["n_samples"])
    kw = dict(n_samples=n, n_boot=int(v["n_boot"]), coverage=float(v["coverage"]), rng=np.random.default_rng(int(v["seed"])))

    def end_of(dens):                         # the two directions along the axis added, comb-averaged, falling envelope
        axis = np.asarray(dens, float).sum(axis=1)
        return end_half(en, falling_envelope(comb_average(en, axis, w)), float(v["decades"])) / Up
    if d.kind == "coherent":                  # no fluctuations: the single shot at the mean field is the ensemble
        from ..strong_field.photoelectron_spectra import sin2_field
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SFAAliasWarning)
            S = resp.response([sin2_field(math.sqrt(d.mean_intensity_wcm2 / _AU_I), w, d.n_cycles)]).data["photoelectron_spectrum"][0]
        S = S.reshape(en.size, 2)
        end = end_of(S)
        return {"value": end, "verdict": None if np.isfinite(end) else "invalid",
                "diagnostics": {"end_readable_on_the_grid": (end, f"< {0.95 * en[-1] / Up:.1f} Up",
                                                             bool(np.isfinite(end) and end < 0.95 * en[-1] / Up))},
                "extra": {"coherent_end_up": end, "extension_up": 0.0, "energies_au": en, "density_axis": S.sum(axis=1),
                          "aliased_shots": sum(1 for c in caught if issubclass(c.category, SFAAliasWarning))},
                "provenance": {"pts_per_cycle": ppc, "n_samples": 1, "level": "coherent (one shot)", "e_top_up": float(en[-1] / Up),
                               "n_energies": int(en.size), "decades": float(v["decades"]),
                               "core": v["core"] if model == "atom/sfa" else "the medium's potential"}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SFAAliasWarning)
        if route == "intensity-shots":
            r = photoelectron_ensemble(resp, d.mean_intensity_wcm2, n_modes=intensity_law_modes(sc), level="intensity",
                                       estimator=v["estimator"], kappa=float(v["kappa"]), **kw)
        else:
            built = sc.build()
            r = photoelectron_ensemble(resp, d.mean_intensity_wcm2, level="amplitude", driver=built.driver, **kw)
    aliased = sum(1 for c in caught if issubclass(c.category, SFAAliasWarning))
    end = end_of(r["spectrum"])
    coh = end_of(r["coherent_spectrum"])
    a = 0.5 * (1.0 - float(v["coverage"]))
    lo = hi = float("nan")
    if r.get("spectrum_replicas") is not None:
        ends = np.array([end_of(x) for x in r["spectrum_replicas"]])
        ends = ends[np.isfinite(ends)]
        if ends.size >= 10:
            lo, hi = (float(x) for x in np.quantile(ends, [a, 1.0 - a]))
    readable = bool(np.isfinite(end))
    return {"value": end, "contributions": _interval(end, lo, hi, float(v["coverage"]), "the end"),
            "diagnostics": {"effective_sample_size": (float(r["ess"]), float(v["min_ess"]), float(r["ess"]) >= float(v["min_ess"])),
                            "end_readable_on_the_grid": (end, f"< {0.95 * en[-1] / Up:.1f} Up", readable and end < 0.95 * en[-1] / Up)},
            "verdict": None if readable else "invalid",
            "extra": {"coherent_end_up": coh, "extension_up": end - coh, "interval_up": (lo, hi), "yield": float(r["yield"]),
                      "yield_ratio_to_coherent": float(r["yield_ratio_to_coherent"]), "energies_au": en,
                      "density_axis": np.asarray(r["spectrum"], float).sum(axis=1),
                      "coherent_density_axis": np.asarray(r["coherent_spectrum"], float).sum(axis=1), "aliased_shots": aliased},
            "provenance": {"pts_per_cycle": ppc, "n_samples": n, "estimator": r["estimator"], "level": r["level"], "seed": int(v["seed"]),
                           "e_top_up": float(en[-1] / Up), "n_energies": int(en.size),
                           "core": v["core"] if model == "atom/sfa" else "the medium's potential", "decades": float(v["decades"])}}


def _pe_route(sc, v, model):
    if sc.driver.kind in ("bsv", "thermal"):
        return ("intensity-shots", "a Gamma intensity law: the ensemble estimators on the exact law (the field's sign is dropped)")
    return ("amplitude-shots", "the driver's own fields (Driver.sample_amplitudes): its sign and phase are kept")


def _pe_cert(sc, v, route, model, parts):
    if sc.driver.kind == "coherent":
        raise QuestionNotApplicable("a coherent driver has one shot: nothing to certify in the shot number")
    n = int(v["n_samples"])
    half = _pe_answer(sc, v, route, model, n_samples=max(n // 2, 4))["value"]
    c = _cert("n_samples", (max(n // 2, 4), n), (half, parts["value"]), float(v["tolerance_up"]),
              note="the end with half the shots (same seed)")
    return (c,), (Contribution.symmetric("shot number", "numerical", c.last_change if math.isfinite(c.last_change) else 0.0,
                                         note="the end with half the shots"),)


# --------------------------------------------------------------------------------------- electron statistics of a tip
_TIP_FILE = _DATA / "tip" / "tungsten_1600nm.json"


@lru_cache(maxsize=8)
def _tip_curve(omega, W_ev, EF_ev, bw):
    """The tip's yield curve: the stored first-principles curves of tungsten at 1600 nm (docs/tip_curves.py) where the
    scenario matches them, otherwise computed (strong_field.tip_statistics; about 10 s per frequency)."""
    from ..strong_field import tip_statistics as T
    try:
        dat = json.loads(_TIP_FILE.read_text())
    except (OSError, ValueError):
        dat = None
    if dat is not None and abs(omega / dat["omega_au"] - 1.0) < 1e-3 and abs(W_ev - float(dat["W_ev"])) < 1e-9:
        key = f"EF{EF_ev:g}_bw{bw:g}"
        if key in dat["curves"]:
            c = dat["curves"][key]
            return {"F": np.array(c["F"]), "J": np.array(c["J"]), "omega": dat["omega_au"], "W": W_ev / 27.211386,
                    "EF": c["EF_ev"] / 27.211386}, f"stored ({key}, docs/tip_curves.py)"
    W, EF = W_ev / 27.211386, EF_ev / 27.211386
    if bw > 0:
        return T.bandwidth_smoothed_curve(omega, W, EF, bw), "computed (bandwidth-smoothed)"
    return T.current_curve(omega, W, EF), "computed"


def _tip_answer(sc, v, route, model, n_u=None):
    from ..strong_field import tip_statistics as T
    p = dict(sc.target.params)
    for k in ("work_function_ev", "fermi_energy_ev", "local_field_vnm"):
        if p.get(k) is None:
            raise QuestionNotApplicable(f"state the tip's {k} (target parameter)")
    curve, source = _tip_curve(round(sc.driver.omega_au, 9), float(p["work_function_ev"]), float(p["fermi_energy_ev"]),
                               float(p.get("rel_bandwidth_fwhm") or 0.0))
    F = float(p["local_field_vnm"]) * T._VNM
    M = intensity_law_modes(sc)
    det = None
    if sc.detector is not None:
        povm = sc.build().detector

        def det(pmf, P=povm):                  # the counter's channels and kernel (a truncated tail leaves the total below 1)
            x = np.asarray(pmf, float)
            for ch in P.pre:
                x = ch.on(x)
            return np.asarray(P.kernel(x), float)
    nu = int(n_u or v["n_u"])
    if not math.isfinite(M):                                   # a coherent driver: Poisson emission, g2 = 1
        lam = float(v["mean_electrons"])
        st = {"g2": 1.0, "fano": 1.0, "mean": lam, "tail": {}, "effective_order_at_mean": T.effective_order(curve, F)}
        share_beyond = 0.0
    else:
        st = T.electron_statistics(curve, F, float(v["mean_electrons"]), M, n_max=int(v["n_max"]), n_u=nu, detector=det)
        from scipy.stats import gamma as _gamma
        u_top = (float(np.max(curve["F"])) / F) ** 2               # shots beyond the curve's top are extrapolated
        a = M / 2.0
        q = np.geomspace(1e-14, 0.5, nu // 2)
        pg = np.concatenate([np.linspace(1e-9, 0.5, nu // 2, endpoint=False), (1 - q)[::-1]])
        wq = np.gradient(pg)
        u = _gamma.ppf(pg, a, scale=1.0 / a)
        Y = T.pulse_yield_curve(curve, F * np.sqrt(np.maximum(u, 1e-30)))
        share_beyond = float(np.sum((wq * Y)[u > u_top]) / np.sum(wq * Y))
    out = {"value": float(st["g2"]),
           "extra": {"fano_emitted": float(st["fano"]), "mean_electrons": float(st["mean"]), "tail_probabilities": st.get("tail", {}),
                     "effective_order_at_mean": float(st["effective_order_at_mean"]), "curve": source,
                     "yield_share_beyond_the_curve": share_beyond},
           "diagnostics": {"yield from shots inside the curve": (share_beyond, 0.01, share_beyond <= 0.01)},
           "provenance": {"n_u": nu, "n_max": int(v["n_max"]), "curve": source}}
    if "detected" in st:
        out["extra"]["detected"] = {"mean": float(st["detected"]["mean"]), "fano": float(st["detected"]["fano"])}
    contributions = []
    if source.startswith("stored") and math.isfinite(M):           # the model terms of the registered predictions
        for alt, label in (((sc.driver.omega_au, float(p["work_function_ev"]), 11.0 if float(p["fermi_energy_ev"]) == 9.0 else 9.0,
                             float(p.get("rel_bandwidth_fwhm") or 0.0)), "Fermi energy (9 against 11 eV)"),
                           ((sc.driver.omega_au, float(p["work_function_ev"]), float(p["fermi_energy_ev"]),
                             0.0 if float(p.get("rel_bandwidth_fwhm") or 0.0) > 0 else 0.09), "bandwidth (9 % against a single frequency)")):
            c_alt, s_alt = _tip_curve(round(alt[0], 9), alt[1], alt[2], alt[3])
            if s_alt.startswith("stored"):
                g_alt = float(T.electron_statistics(c_alt, F, 1.0, M, n_max=int(v["n_max"]), n_u=nu)["g2"])
                contributions.append(Contribution(label, "model", max(st["g2"] - g_alt, 0.0), max(g_alt - st["g2"], 0.0),
                                                  note=f"g2 = {g_alt:.4g} with the other stored curve"))
    out["contributions"] = tuple(contributions)
    return out


def _tip_cert(sc, v, route, model, parts):
    n = int(v["n_u"])
    g2 = _tip_answer(sc, v, route, model, n_u=2 * n)["value"]
    c = _cert("n_u", (n, 2 * n), (parts["value"], g2), 1e-3 * abs(parts["value"]), note="shot quadrature in the probability")
    return (c,), (Contribution.symmetric("shot quadrature", "numerical", c.last_change, note=f"{n} against {2 * n} nodes"),)


# -------------------------------------------------------------------------------------------- solid harmonic yield
def _solid_breakdown(sc, v):
    from ..solids.clamp import breakdown_field
    from .directions import _FBD
    mat = sc.target.build()
    key = (sc.target.species, round(sc.driver.omega_au, 6), int(v["n_k"]), int(v["pts_per_cycle"]))
    if v.get("breakdown_field_vpa") is not None:
        _FBD[key] = float(v["breakdown_field_vpa"]) * 0.0194469
    elif key not in _FBD:
        _FBD[key] = breakdown_field(mat, sc.driver.omega_au, n_k=int(v["n_k"]), pts_per_cycle=int(v["pts_per_cycle"]))
    return mat, _FBD[key]


def _solid_yield_answer(sc, v, route, model, n_nodes=None):
    from ..solids.clamp import bsv_ensemble
    from ..solids.response import SolidResponse
    from ..solids.saturation import solid_harmonic_end
    mat, F_bd = _solid_breakdown(sc, v)
    w = sc.driver.omega_au
    orders = list(range(1, int(v["max_order"]) + 1))
    q = int(v["order"])
    if q not in orders:
        raise ValueError("order must lie in 1..max_order")
    M = intensity_law_modes(sc)
    if not math.isfinite(M):
        raise QuestionNotApplicable("a coherent driver has no ensemble: its yield is the coherent one (ratio 1)")
    r = bsv_ensemble(mat, w, float(v["x"]), F_bd, orders, n_modes=M, n_nodes=int(n_nodes or v["n_nodes"]), n_cycles=sc.driver.n_cycles,
                     pts_per_cycle=int(v["pts_per_cycle"]), n_k=int(v["n_k"]))
    T = sc.driver.n_cycles * 2 * np.pi / w
    F = F_bd * math.sqrt(float(v["x"]))
    sr = SolidResponse(mat, w, n_cycles=sc.driver.n_cycles, pts_per_cycle=int(v["pts_per_cycle"]), orders=orders, n_k=int(v["n_k"]))
    b = sr.response([lambda t: F * np.sin(np.pi * np.asarray(t) / T) ** 2 * np.cos(w * np.asarray(t))],
                    ("harmonic_intensities", "interband_intensities"))
    comp = "interband" if v["component"] == "interband" else "total"
    coh = {"total": np.asarray(b["harmonic_intensities"][0], float), "interband": np.asarray(b["interband_intensities"][0], float)}
    ens = {"total": np.asarray(r["ensemble_total"], float), "interband": np.asarray(r["ensemble_interband"], float)}
    if not (np.all(np.isfinite(ens[comp])) and np.all(np.isfinite(coh[comp]))):
        raise FloatingPointError("the Bloch equations diverged for the strongest shots: raise pts_per_cycle")
    i = orders.index(q)
    q_gap = mat.band_model.gap_range()[0] / w
    return {"value": float(ens[comp][i] / coh[comp][i]),
            "extra": {"ensemble_yield": float(ens[comp][i]), "coherent_yield": float(coh[comp][i]), "orders": orders,
                      "ensemble_spectrum": ens[comp], "coherent_spectrum": coh[comp], "ensemble_end": float(r[f"end_{comp}"]),
                      "coherent_end": float(solid_harmonic_end(orders, coh[comp], q_gap)), "gap_order": float(q_gap),
                      "probability_beyond_breakdown": float(r["probability_beyond_breakdown"]), "breakdown_field_vpa": F_bd / 0.0194469},
            "diagnostics": {"order above the gap": (q, float(q_gap), q > q_gap)},
            "provenance": {"breakdown_field": "given" if v.get("breakdown_field_vpa") is not None else "bisection", "component": comp}}


def _solid_yield_cert(sc, v, route, model, parts):
    n = int(v["n_nodes"])
    r2 = _solid_yield_answer(sc, v, route, model, n_nodes=2 * n)["value"]
    c = _cert("n_nodes", (n, 2 * n), (parts["value"], r2), 0.05 * abs(parts["value"]), note="shots of the Gamma law (split quadrature)")
    return (c,), (Contribution.symmetric("shot quadrature", "numerical", c.last_change, note=f"{n} against {2 * n} nodes"),)


# -------------------------------------------------------------------------------------------- harmonic modes
def _modes_answer(sc, v, route, model, n_shots=None):
    from ..propagation.macroscopic_bsv import _interp_log
    from ..propagation.phasematching import dipole_phase_coefficient
    from ..propagation.schmidt_modes import emission_schmidt_modes
    from .directions import _sfa_grid
    M = intensity_law_modes(sc)
    q = int(v["harmonic"])
    alpha = 0.0 if v["trajectory"] == "none" else dipole_phase_coefficient(v["trajectory"], q) * 1e4      # cm^2/W
    if not math.isfinite(M):
        return {"value": 1.0, "extra": {"occupations": [1.0], "first_mode_fraction": 1.0, "alpha_cm2_per_w": alpha},
                "validity_note": "a coherent driver: every shot is the same field, one mode exactly"}
    g = _sfa_grid(sc.target.ionization_potential, sc.driver.omega_au, sc.driver.n_cycles, sc.target.param("rate_model"))
    col = int(np.argmin(np.abs(g["harmonics"] - q)))

    def yf(loc):
        sh = np.asarray(loc).shape
        spec, _, _ = _interp_log(g, np.asarray(loc, float).ravel())
        return spec[:, col].reshape(sh)
    r = emission_schmidt_modes(yf, sc.driver.mean_intensity_wcm2, n_modes=M, alpha=alpha, geometry=v["geometry"],
                               n_grid=int(v["n_grid"]), n_shots=int(n_shots or v["n_shots"]))
    occ = np.asarray(r["occupations"], float)
    return {"value": float(r["schmidt_number"]),
            "extra": {"occupations": occ[:8].tolist(), "first_mode_fraction": float(r["first_mode_fraction"]), "alpha_cm2_per_w": alpha},
            "provenance": {"n_shots": int(n_shots or v["n_shots"]), "n_grid": int(v["n_grid"]), "geometry": v["geometry"]}}


def _modes_cert(sc, v, route, model, parts):
    n = int(v["n_shots"])
    k2 = _modes_answer(sc, v, route, model, n_shots=2 * n)["value"]
    c = _cert("n_shots", (n, 2 * n), (parts["value"], k2), 0.01 * abs(parts["value"]), note="shots of the Gamma law")
    return (c,), (Contribution.symmetric("shot quadrature", "numerical", c.last_change, note=f"{n} against {2 * n} shots"),)


# -------------------------------------------------------------------------------------------- certification budget
_NAMED = {0.0: "gaussian", -1.2: "uniform", 3.0: "laplace", 6.0: "exponential", 12.0: "chi2_1"}


def _noise_kurtosis(sc, v):
    if v["noise_kurtosis"] is not None:
        return float(v["noise_kurtosis"]), "given"
    if sc.detector is not None and sc.detector.kind == "electron_counter" and float(sc.detector.param("dark_mean")) > 0:
        from ..povm import excess_kurtosis_of
        povm = sc.build().detector
        vac = np.zeros(int(sc.detector.param("n_max")) + 1)
        vac[0] = 1.0
        return float(excess_kurtosis_of(povm, vac)), "detector: the electron counter's dark counts"
    return 0.0, "Gaussian noise (no kurtosis given, no counting detector with dark counts)"


def _cert_answer(sc, v, route, model):
    from ..casestudies import certification_criterion
    kn, src = _noise_kurtosis(sc, v)
    r = certification_criterion([float(v["rho"])], squeezing_fraction=float(v["squeezing_fraction"]), k_sigma=float(v["k_sigma"]),
                                power=float(v["power"]), signal_kurtosis=float(v["signal_kurtosis"]), noise_kurtosis=kn)
    N = float(r["events"][0])
    return {"value": N, "extra": {"noiseless_events": float(r["noiseless_events"]), "ratio_to_noiseless": float(r["ratio"][0]),
                                  "asymptote": float(r["asymptote"][0]), "asymptote_general": float(r["asymptote_general"][0]),
                                  "noise_kurtosis": kn, "noise_kurtosis_source": src, "scope": r["scope"]},
            "provenance": {"noise_kurtosis_source": src}}


def _cert_cert(sc, v, route, model, parts):
    from ..casestudies import certification_monte_carlo
    ks, kn = float(v["signal_kurtosis"]), float(parts["extra"]["noise_kurtosis"])
    named = {k: n for k, n in _NAMED.items()}
    sig = next((n for k, n in named.items() if abs(k - ks) < 1e-9), None)
    noi = next((n for k, n in named.items() if abs(k - kn) < 1e-9), None)
    if sig is None or noi is None:
        raise QuestionNotApplicable("the Monte-Carlo certificate simulates named distributions: excess kurtosis 0, -1.2, 3, 6 or 12")
    mc = certification_monte_carlo(float(v["rho"]), squeezing_fraction=float(v["squeezing_fraction"]), signal=sig, noise=noi,
                                   k_sigma=float(v["k_sigma"]), power=float(v["power"]), n_trials=int(v["mc_trials"]), seed=int(v["seed"]))
    N = float(parts["value"])
    c = Certificate("events (closed form, Monte Carlo)", ("closed form", f"{int(v['mc_trials'])} simulated certifications"),
                    (N, float(mc["events"])), 0.15 * N, bool(abs(mc["events"] - N) <= 0.15 * N),
                    note=f"signal {sig}, noise {noi}; the Monte Carlo's own standard error at this trial number is about 10 %")
    return (c,), ()


# ------------------------------------------------------------------------------------------------ registration
_ATOMS = ("atom/sfa", "atom/tdse1d")
CATALOGUE_QUESTIONS = [
    register_question(Question(
        name="photoelectron_spectrum", direction="photoelectrons",
        summary="the ensemble photoelectron spectrum along the polarization axis under a quantum driver, and the end of its plateau",
        answer=_pe_answer, certify=_pe_cert, choose_route=_pe_route, routes=("intensity-shots", "amplitude-shots"), models=_ATOMS,
        requires=(requirement("single emitter", lambda sc: sc.medium is None, "one atom; a medium needs the macroscopic questions"),),
        inputs={"e_max_up": Param(float, None, optional=True, bounds=(4.0, None),
                                  doc="top of the energy grid in Up of the mean field (None: 1.25 times the strongest shot's end)"),
                "de_photons": Param(float, 0.2, bounds=(0.01, 0.5), doc="energy spacing in photon energies"),
                "n_samples": Param(int, 64, bounds=(4, None)),
                "estimator": Param(str, "importance", choices=("importance", "plain", "stratified", "qmc")),
                "kappa": Param(float, 2.0, bounds=(1.0, None)), "n_boot": Param(int, 200, bounds=(20, None)),
                "coverage": Param(float, 0.68, bounds=(0.5, 0.99)), "seed": Param(int, 0, bounds=(0, None)),
                "decades": Param(float, 2.5, bounds=(0.5, 6.0), doc="the scale-free end: the drop below S(E/2), in decades"),
                "core": Param(str, "zero_range", choices=_CORES, doc="the SFA's rescattering core"),
                "pts_per_cycle": Param(int, None, optional=True, bounds=(40, None), doc="None: alias-free for the strongest shot"),
                "max_pts_per_cycle": Param(int, 2400, bounds=(100, None)), "min_ess": Param(float, 10.0, bounds=(1.0, None)),
                "tolerance_up": Param(float, 0.5, bounds=(0.0, None))},
        evidence=("photoelectrons",), output="end of the ensemble spectrum along the axis (Up of the mean field; extras: the coherent "
                                             "end, the spectra, the yield ratio)", units="Up", observes="electron")),
    register_question(Question(
        name="electron_number_statistics", direction="photoelectrons",
        summary="the electron-number statistics of a metal tip under a fluctuating driver (first-principles emission)",
        answer=_tip_answer, certify=_tip_cert, routes=("gamma-mixed-poisson",), models=("tip/metal_emission",),
        requires=(requirement("counting or ideal detection", lambda sc: sc.detector is None or sc.detector.kind == "electron_counter",
                              "the electron number is recorded by an electron counter"),),
        inputs={"mean_electrons": Param(float, 1.0, bounds=(0.0, None)), "n_u": Param(int, 4000, bounds=(100, None)),
                "n_max": Param(int, 400, bounds=(10, None))},
        evidence=("tip_emission",), output="electron-number g2 (extras: Fano factors emitted and detected, tails, effective order)", units="",
        observes="electron")),
    register_question(Question(
        name="solid_harmonic_yield", direction="solids",
        summary="the ensemble yield of a solid's harmonic under a quantum driver over the coherent yield at the same mean intensity",
        answer=_solid_yield_answer, certify=_solid_yield_cert, routes=("line-ensemble",), models=("material/sbe",),
        inputs={"order": Param(int, 13, bounds=(1, None)), "x": Param(float, 0.2, bounds=(0.01, 2.0), doc="mean intensity / I_bd"),
                "component": Param(str, "total", choices=("total", "interband")), "n_nodes": Param(int, 12, bounds=(4, None)),
                "pts_per_cycle": Param(int, 300, bounds=(200, None)), "n_k": Param(int, 64, bounds=(16, None)),
                "max_order": Param(int, 30, bounds=(5, None)), "breakdown_field_vpa": Param(float, None, optional=True, bounds=(0.0, None))},
        evidence=("solids", "rasputnyi2024"), output="ensemble over coherent yield of the order (extras: spectra, ends, breakdown)",
        units="")),
    register_question(Question(
        name="harmonic_modes", direction="collective",
        summary="the Schmidt number of a harmonic's emitted field under a fluctuating driver (spatial or temporal modes)",
        answer=_modes_answer, certify=_modes_cert, routes=("local-emission",), models=("atom/sfa",),
        inputs={"harmonic": Param(int, 19, bounds=(3, None)), "geometry": Param(str, "spatial", choices=("spatial", "temporal")),
                "trajectory": Param(str, "short", choices=("short", "long", "none"), doc="the dipole phase (none: without it)"),
                "n_shots": Param(int, 64, bounds=(8, None)), "n_grid": Param(int, 160, bounds=(16, None))},
        evidence=("collective_emission",), output="Schmidt number K (extras: occupations, first-mode fraction)", units="")),
    register_question(Question(
        name="certification_budget", direction="metrology",
        summary="the events needed to certify a variance reduction (squeezing) with additive, state-independent noise per event",
        answer=_cert_answer, certify=_cert_cert, routes=("variance-test",),
        inputs={"rho": Param(float, bounds=(0.0, None), doc="the ratio of the quantum (vacuum) variance to the noise variance per event"),
                "squeezing_fraction": Param(float, 0.3, bounds=(1e-6, 0.999)), "k_sigma": Param(float, 2.0, bounds=(0.0, None)),
                "power": Param(float, 0.95, bounds=(0.5, 0.9999)), "signal_kurtosis": Param(float, 0.0, bounds=(-2.0, None)),
                "noise_kurtosis": Param(float, None, optional=True, bounds=(-2.0, None), doc="None: from a counting detector's dark counts, or 0"),
                "mc_trials": Param(int, 400, bounds=(50, None)), "seed": Param(int, 0, bounds=(0, None))},
        evidence=("detector_metrology", "scaling_laws"), output="events per setting (extras: ratio to the noiseless count, asymptote)",
        units="events")),
]


# ------------------------------------------------------------------------------------------------ routes
def _aliased(sc, v, parts):
    n = int(parts["extra"]["aliased_shots"])
    return (n, 0, n == 0)


def _end_photons(sc, v, parts):
    return (float(parts["value"]) * sc.driver.ponderomotive_au + sc.target.ionization_potential) / sc.driver.omega_au


def _curve_share(sc, v, parts):
    s = float(parts["extra"]["yield_share_beyond_the_curve"])
    return (s, 0.01, s <= 0.01)


def _rho_regime(sc, v, parts):
    n = float(parts["value"])
    return (n, 30.0, n >= 30.0)


_PE_ASSUMPTIONS = ("one atom; the SFA with depletion and first-Born rescattering on the stated core (record photoelectrons)",)
register_question_route(QuestionRoute(
    "intensity-shots", "the ensemble over the exact Gamma law of the shot intensity with a fixed sin^2 pulse (the ensemble estimators)",
    drivers=("bsv", "thermal"), photon_order=_end_photons,
    conditions=(("alias-free shots (semiclassical.sfa_photoelectrons)", _aliased, "marginal"),),
    assumptions=_PE_ASSUMPTIONS + ("the field's sign is dropped: shots of either sign are the same pulse",),
    checks=("photoelectrons",)))
register_question_route(QuestionRoute(
    "amplitude-shots", "the ensemble over the driver's own fields (sampled complex amplitudes; sign and phase kept)",
    drivers=("coherent", "bsv", "thermal", "amplitude_squeezed", "phase_squeezed", "two_colour"), photon_order=_end_photons,
    conditions=(("alias-free shots (semiclassical.sfa_photoelectrons)", _aliased, "marginal"),),
    assumptions=_PE_ASSUMPTIONS, checks=("photoelectrons",)))
register_question_route(QuestionRoute(
    "gamma-mixed-poisson", "Poisson emission at the shot's pulse yield, mixed over the Gamma law of the shot intensity "
    "(strong_field.tip_statistics)", drivers=("coherent", "bsv", "thermal"),
    photon_order=lambda sc, v, parts: float(parts["extra"]["effective_order_at_mean"]),
    conditions=(("yield of shots beyond the curve's top (extrapolated)", _curve_share, "marginal"),),
    assumptions=("a slowly varying envelope: the pulse yield is the time integral of the static current (Yalunin-Gulde-Ropers)",),
    checks=("tip_emission",)))
register_question_route(QuestionRoute(
    "local-emission", "the adiabatic local emission of each shot across the focus or the pulse, and the mutual coherence over the "
    "shots (propagation.schmidt_modes)", drivers=("coherent", "bsv", "thermal"), photon_order=lambda sc, v, parts: float(v["harmonic"]),
    assumptions=("no propagation: the single-atom field at each point of the focus or the pulse, with the dipole phase -alpha I",),
    checks=("collective_emission",)))
register_question_route(QuestionRoute(
    "variance-test", "the sample-variance test of a variance reduction against a calibrated reference (casestudies."
    "certification_criterion)", average="none",
    conditions=(("normal approximation of the test (at least 30 events)", _rho_regime, "marginal"),),
    assumptions=("additive noise independent of the state; coincidence-ratio tests (click antibunching) are outside it",),
    checks=("detector_metrology", "scaling_laws")))
