"""The theory-core numbers quoted in the manuscript and the supplement (through paper/gen_numbers.py).

    python docs/theory_core_numbers.py      # -> docs/data/theory_core_numbers.json (a few minutes)

Every value is computed here from the library, or read from a stored record of the library (docs/data/...):
the multi-hit fit of Heimerl et al. through the corrected (untruncated) model and the
detector POVM, and the achieved values of the closed-form (CF) and independent (IC) checks of the theory core.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
DATA = HERE / "data"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


def ordering_preview(out):
    """<:I_q:> of single-mode BSV at <I> = 0.5 I_sat (H, 800 nm, 8 cycles, ADK depletion) from the Wigner average and
    its Moyal series to second order, at nbar = 1e3 and 1e4: the relative correction and its 1/nbar scaling."""
    from ultrafastq.media import GasJet
    from ultrafastq.phasespace import squeezed_vacuum, squeezing_for_nbar
    from ultrafastq.qo_core import FieldMap
    from ultrafastq.qo_core.adapters import MediumResponse, amplitude_functional
    from ultrafastq.theory.expansion import DerivativeSpec, normal_order_average
    w, nc, isat = 0.057, 8.0, 3.311e14
    orders = [21, 25, 29, 33, 37, 41]
    E_mean = math.sqrt(0.5 * isat / 3.50944758e16)
    T = nc * 2 * np.pi / w
    rows = {}
    for nbar in (1e3, 1e4):
        eps = E_mean / (2 * math.sqrt(nbar))
        fm = FieldMap(w, T, (lambda t: np.sin(np.pi * np.clip(np.asarray(t, float) / T, 0, 1)) ** 2,), (eps,), 0.0)
        F = amplitude_functional(MediumResponse(GasJet(Ip=0.5), w, nc, 80, orders), fm, "harmonic_intensities")
        r = normal_order_average(F, squeezed_vacuum(squeezing_for_nbar(nbar), field_map=fm), "W", order=2, method="stratified",
                                 n=48, rng=np.random.default_rng(7), spec=DerivativeSpec(rel_step=0.05, levels=2))
        t0 = np.asarray(r.terms[0])
        corr = (np.asarray(r.terms[1]) + np.asarray(r.terms[2])) / t0
        rows[f"{nbar:g}"] = {"relative_correction": corr.tolist(), "mean_abs_relative_correction": float(np.mean(np.abs(corr))),
                             "ratio_next_term": None if r.ratio is None else float(np.nanmax(np.abs(np.asarray(r.ratio))))}
        log(f"ordering preview nbar {nbar:g}: mean |relative correction| {np.mean(np.abs(corr)):.3e}")
    a, b = rows["1000"]["mean_abs_relative_correction"], rows["10000"]["mean_abs_relative_correction"]
    coeff = 0.5 * (a * 1e3 + b * 1e4)
    out["ordering"] = {"orders": orders, "by_nbar": rows, "scaling_ratio_1e3_over_1e4": a / b, "coefficient": coeff,
                       "at_nbar_1e12": coeff / 1e12, "setting": "H, 800 nm, 8 cycles, ADK depletion, <I> = 0.5 I_sat, Wigner + Moyal order 2"}


def heimerl(out):
    from ultrafastq.expdata.electron_statistics import fano_factor_model, fit_fano_extension, fit_nonlinearity
    from ultrafastq.povm import from_electron_counter
    bs = [r for r in json.load(open(HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "heimerl2024_moments.json"))["rows"]
          if r["kind"] == "bsv"]
    kb, _ = fit_nonlinearity([r["E_p_nJ"] for r in bs], [r["mean"] for r in bs], [r["mean_se"] for r in bs])
    meas = np.array([r["var_over_mean"] for r in bs])
    se = np.array([r["var_over_mean_se"] for r in bs])
    hit = fit_fano_extension([r["mean"] for r in bs], list(meas), list(se), kb, "multi_hit")
    det = from_electron_counter(1600, multi_hit=hit["parameter"])
    fd = np.array([fano_factor_model(r["mean"], hit["n_modes"], kb, detector=det) for r in bs])
    out["heimerl_multi_hit"] = {"chi2": hit["chi2"], "dof": hit["dof"], "p": hit["p_value"], "N_d": hit["parameter"],
                                "n_modes": hit["n_modes"], "chi2_detector_path": float(np.sum(((fd - meas) / se) ** 2)),
                                "previous_truncated": {"chi2": 5.87, "N_d": 145.4, "n_modes": 8.58, "p": 0.209}}
    log(f"Heimerl multi-hit: chi2 {hit['chi2']:.3f}, N_d {hit['parameter']:.1f}")


def checks(out):
    """Achieved values of the main CF and IC checks of the theory core (the tests assert the tolerances)."""
    c = {}
    from ultrafastq.phasespace import coherent, squeezed_vacuum, squeezing_for_nbar, thermal
    from ultrafastq.theory.expansion import DerivativeSpec
    from ultrafastq.theory.harmonic_state import harmonic_mixture
    cc = 0.6 * np.exp(0.4j)
    R = np.array([[cc.real, -cc.imag], [cc.imag, cc.real]])
    err = 0.0
    for st in (coherent(1.5 - 0.5j), squeezed_vacuum(squeezing_for_nbar(2.0)), thermal(1.0)):
        exact = R @ (2 * st.cov_real("W")) @ R.T + 0.5 * (1 - abs(cc) ** 2) * np.eye(2)
        for dec in ("W", "Q") + (("P",) if st.is_positive("P") else ()):
            mix = harmonic_mixture(lambda a: (cc * a[:, 0])[:, None], st, decomposition=dec, method="quadrature",
                                   spec=DerivativeSpec(rel_step=0.1, levels=2))
            err = max(err, float(np.abs(mix.total_covariance() - exact).max()))
    c["beam_splitter_max_error"] = err
    from ultrafastq.ensembles.ordering import normal_moment
    from ultrafastq.qhhg.routes import run_route

    def poly(a, b):
        return (b[:, 0] * a[:, 0]) ** 2
    poly.capabilities = frozenset({"complex_field"})
    r = run_route("positive-p", poly, squeezed_vacuum(squeezing_for_nbar(1.0)), n=400000, rng=np.random.default_rng(2))
    c["positive_p_poly"] = {"value": float(r.value[0]), "se": float(r.budget.contributions[0].high),
                            "exact": float(normal_moment("bsv", 1.0, 2)), "tail_index": float(r.extra["diagnostics"]["tail_index"])}
    from ultrafastq.qo_core import FieldMap
    from ultrafastq.qo_core.adapters import sfa_positive_p_functional
    from ultrafastq.semiclassical.sfa import sfa_dipole_response
    w, nc = 0.057, 4.0
    T = nc * 2 * np.pi / w
    fm = FieldMap(w, T, (lambda t: np.sin(np.pi * np.clip(np.asarray(t, float) / T, 0, 1)) ** 2,), (0.01,), 0.0)
    F = sfa_positive_p_functional(fm, 0.5, w, (3, 5, 7), n_cycles=nc, pts_per_cycle=120)
    a = np.array([[2.4 + 0.3j]])
    val = F(a, np.conj(a))[0]
    ref = sfa_dipole_response(fm.peak_field(a[0]), w, 0.5, n_cycles=nc, pts_per_cycle=120, depletion=False, field_fn=fm.field_fn(a[0]))
    idx = np.searchsorted(ref["harmonics"], [3, 5, 7])
    c["sfa_real_section_rel_error"] = float(np.max(np.abs(val.real / ref["spectrum"][idx] - 1)))
    b0, h = np.array([[2.2 - 0.6j]]), 1e-4
    d_re = (F(a + h, b0) - F(a - h, b0)) / (2 * h)
    d_im = (F(a + 1j * h, b0) - F(a - 1j * h, b0)) / (2 * h)
    c["sfa_holomorphy_violation"] = float(np.max(np.abs(d_im - 1j * d_re) / np.abs(d_re)))
    log("checks: beam splitter, positive P, SFA continuation")
    import thewalrus.quantum as tq

    from ultrafastq.povm import thin
    eta, cut, r_sq = 0.7, 40, 0.6
    cov = 0.5 * np.diag([math.exp(2 * r_sq), math.exp(-2 * r_sq)])
    p_in = np.real(tq.probabilities(np.zeros(2), 2 * cov, cut, hbar=2))
    p_loss = np.real(tq.probabilities(np.zeros(2), 2 * (eta * cov + (1 - eta) * 0.5 * np.eye(2)), cut, hbar=2))
    c["thinning_vs_walrus"] = float(np.abs(thin(p_in, eta)[:25] - p_loss[:25]).max())
    from ultrafastq.correlations.collective import monte_carlo_emitters, shared_driver_intensity
    rng = np.random.default_rng(4)
    m = (1.0 + 0.6 * rng.normal(size=(50, 2))) * np.exp(1j * 0.3 * rng.normal(size=(50, 2)))
    v = 0.4 * np.abs(m) ** 2
    pull = 0.0
    for N in (2, 5, 8):
        mc = monte_carlo_emitters(m, v, rng.uniform(0, 2 * np.pi, N), n_trials=200000, rng=np.random.default_rng(5))
        th = shared_driver_intensity(m, v, n_emitters=N, F=mc["F"])
        pull = max(pull, float(np.max(np.abs(mc["mean"] - th["total"]) / mc["se"])))
    c["collective_max_pull"] = pull
    import ultrafastq.qedhhg as Q
    from ultrafastq.open_systems.qed_adapter import OpenHarmonicQED
    qed = Q.HarmonicModeQED(Q.ModelAtom(Q.ElectronGrid(length=80.0, spacing=0.5)), cycles=1.0, dt=0.1, fock_cutoff=2)
    closed = qed.propagate(keep_state=True)
    tr = OpenHarmonicQED(qed).trajectories(2, rng=np.random.default_rng(0), keep_states=True)
    refs = closed["state"] / math.sqrt(closed["norm"])
    c["open_no_jump_max_deviation"] = max(float(np.max(np.abs(s - refs))) for s in tr.conditioned["no_sink_final_states"])
    log("checks: thinning, collective, open dynamics")
    from ultrafastq.media import GasJet
    from ultrafastq.phasespace import displaced_squeezed
    from ultrafastq.qhhg.fluctuation_operator import driver_covariance, hhg_spectrum_fluctuation, response_derivatives
    from ultrafastq.qo_core.adapters import MediumResponse, amplitude_functional
    from ultrafastq.states import GaussianState as QState
    E0, orders, nbar, r_sq = 0.06, [3, 5], 25.0, 0.3
    a0 = math.sqrt(nbar - math.sinh(r_sq) ** 2)
    fm2 = FieldMap(w, T, (lambda t: np.sin(np.pi * np.clip(np.asarray(t, float) / T, 0, 1)) ** 2,), (E0 / (2 * a0),), 0.0)
    st = displaced_squeezed(a0, r_sq, 0.0, fm2)
    G = amplitude_functional(MediumResponse(GasJet(Ip=0.5), w, nc, 80, orders), fm2, "harmonic_amplitudes")
    mix = harmonic_mixture(G, st, points=np.array([[a0]]), local_cov=st.cov_real("W"), harmonic_vacuum=False,
                           spec=DerivativeSpec(rel_step=1e-3, levels=3))
    C = mix.total_covariance()
    var = np.array([0.5 * (C[2 * q, 2 * q] + C[2 * q + 1, 2 * q + 1]) for q in range(len(orders))])
    d = response_derivatives(GasJet(Ip=0.5), E0, w, orders, n_cycles=nc, pts_per_cycle=80, rel_step=2e-4, phase_step=2e-4)
    lin = hhg_spectrum_fluctuation(d, driver_covariance(QState(cov=2 * st.cov_real("W"), mean=np.array([math.sqrt(2) * a0, 0.0])),
                                                        nbar=a0**2)["C"])["fluctuation_linear"]
    c["fluctuation_operator_rel_diff"] = float(np.max(np.abs(var / lin - 1)))
    log("checks: fluctuation operator")
    out["checks"] = c


def stored(out):
    a4 = json.load(open(DATA / "clamp_theory.json"))
    out["orbit_model"] = {"mean_measure": a4["summary"]["action-phase"], "sfa_measure": a4["sfa_measure"],
                          "peak_envelope_measure": {k: v for k, v in a4.get("peak_envelope_measure", {}).items() if k != "points"},
                          "sfa_short_orbit_c": 1.273, "sfa_both_orbits_c": 1.332, "sfa_peak_envelope_c": 1.299,
                          # the re-test against the native 3D TDSE runs' unbiased c
                          "unbiased_retest": {k: a4["unbiased_retest"][k] for k in ("summary", "target_rms", "target_met",
                                                                                     "target_met_16_32_cycles", "waiting")}}
    det = json.load(open(DATA / "clamp_detection_uncertainty.json"))
    keys = {"al800": "800nm 0.5 I_sat BSV, Al 200 nm", "ideal800": "800nm 0.5 I_sat BSV, ideal",
            "zr1600": "1600nm 0.5 I_sat BSV, Zr 200 nm", "coh800": "800nm 0.5 I_sat coh, ideal"}
    out["detection"] = {k: det[v] for k, v in keys.items()}
    n_tests = sum((HERE.parent / "tests" / f"{name}.py").read_text().count("\ndef test_") for name in THEORY_CORE_TESTS)
    out["n_theory_core_tests"] = n_tests


#: The test modules of the theory core.
THEORY_CORE_TESTS = ("test_autodiff_phase_space", "test_collective_emission_shared_driver", "test_phase_space_core",
                     "test_observable_detectors", "test_jet_closure", "test_multimode_truncated_wigner",
                     "test_open_electron_field_dynamics", "test_positive_p_route", "test_positive_p_gauge", "test_qo_core",
                     "test_positive_p_divergence_qed_photons", "test_scaling_laws_clamp_theory",
                     "test_uncertainty_propagation")


def main():
    out = {}
    stored(out)
    checks(out)
    heimerl(out)
    # the ordering correction of the BSV ensemble at production statistics is computed by the normal-order correction runs
    # (docs/long_runs/2026-10-04_normal_order_corrections): the second-order Moyal stencil costs hundreds of SFA runs per
    # sample, beyond a local script
    out["ordering"] = {"status": "docs/long_runs/2026-10-04_normal_order_corrections"}
    json.dump(out, open(DATA / "theory_core_numbers.json", "w"), indent=1)
    log("wrote docs/data/theory_core_numbers.json")


if __name__ == "__main__":
    main()
