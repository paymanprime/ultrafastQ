# SPDX-License-Identifier: MIT
"""Library records of the theory core and the model hierarchy: the consistency matrix, the scaling laws.2, the theory
core and the propagation level.

Registered with the survey records (``benchmarks.records_survey`` merges ``CORE_VALIDATORS`` and ``CORE_META``).

* ``consistency_matrix`` — the cells of ``hierarchy.consistency_matrix`` that no other record carries, computed in the
  run (``compute=True``): the 1D and SFA levels against the stored 3D TDSE, the thin jet in the (r, z) and (r, z, t)
  models, the PDC source against the Gamma law, and the orbit model of c against the native 3D TDSE runs' unbiased c. A
  consistent cell passes, an inconsistent one is a limit of validity, a documented one (no tolerance) passes
  with its difference recorded.  The other cells name the checks of other records that carry them (``Cell.check``).
* ``scaling_laws`` — every law of ``theory.laws`` inside its domain against a model of the library computed in the run.
* ``theory_core`` — the closed forms and exact limits of the theory core (its tests, as suite checks with
  evidence labels).
* ``propagation_closed_forms`` — the propagated driver and the (r, z, t) level  against closed forms and exact limits.
"""
from __future__ import annotations

from pathlib import Path as _Path

from .datasets import BenchmarkDataset, _register
from .validation import ValidationResult

__all__ = ["CORE_VALIDATORS", "CORE_META"]

_register(BenchmarkDataset(
    key="consistency_matrix", library_record=True,
    paper="ultrafastq: the consistency matrix of the model hierarchy, adjacent levels compared on shared observables",
    year=2026, reference="hierarchy.consistency", doi="",
    platform="the library's levels against each other at stated parameters: the cells that no other record carries, computed "
             "in the run; every other cell names the check that carries it",
    quantities={}, missing_for_quantitative=["a published comparison of the levels (the cells compare the library's own models)"]))


def _consistency_matrix_validator() -> list:
    """The cells of the consistency matrix carried by this record (``Cell.check`` = "consistency_matrix/<name>")."""
    from ..hierarchy.consistency import consistency_matrix
    out = []
    for c in consistency_matrix(compute=True):
        rec, _, name = c.check.partition("/")
        if rec != "consistency_matrix":
            continue
        if c.status == "pending":
            raise RuntimeError(f"consistency cell {c.id} is pending in the record that computes it")
        if c.tolerance is None:
            expected = "documented: the difference is recorded without a tolerance"
        else:
            expected = f"|difference| <= {c.tolerance:g}"
        out.append(ValidationResult("consistency_matrix", name, c.status != "inconsistent", float(c.difference), expected,
                                    detail=f"{c.lower} against {c.higher}, {c.observable}; {c.parameters}. {c.detail}"))
    return out


_register(BenchmarkDataset(
    key="scaling_laws", library_record=True,
    paper="ultrafastq: the scaling laws of theory.laws evaluated inside their domains against the library's models",
    year=2026, reference="theory.laws", doi="",
    platform="every registered law against a model of the library computed in the run (classical returns, the SFA, the "
             "cycle-averaged rates, the phase-space engine, the N-emitter Monte Carlo, the certification criterion) or "
             "against the native 3D TDSE runs' unbiased clamp factors",
    quantities={}, missing_for_quantitative=["measured cutoffs, saturation intensities and clamp factors (the laws are tested against the library's models)"]))


def _scaling_laws_validator() -> list:
    """Each law of ``theory.laws`` inside its domain against a model of the library."""
    import json as _json
    import math as _math
    import os as _os

    import numpy as np

    from ..theory.laws import get_law, list_laws
    key, out = "scaling_laws", []
    W, AU = 0.057, 3.50944758e16
    # three_step_cutoff: the classical return energy of electrons born at rest (classical trajectories)
    from ..semiclassical.clamp_theory import return_curve
    rc = return_curve()
    law = get_law("three_step_cutoff")
    I = 2e14
    up = I / AU / (4 * W * W)
    classical = (0.5 + rc["E_max_over_Up"] * up) / W
    dev = abs(law.evaluate(Ip=0.5, omega=W, intensity_wcm2=I) / classical - 1.0)
    try:
        law.evaluate(Ip=0.5, omega=W, intensity_wcm2=1e12)
        refused = False
    except ValueError:
        refused = True
    out.append(ValidationResult(key, "three_step_cutoff_from_classical_returns", bool(dev <= 2e-3 and refused), dev,
                                "within 0.2 % of the classical maximum return energy; refused outside its domain",
                                detail=f"the classical return energy maximum {rc['E_max_over_Up']:.4f} U_p (born at "
                                       f"{_math.degrees(rc['phi_birth']):.1f} deg, returning at {_math.degrees(rc['phi_return']):.1f} deg) "
                                       f"against the law's 3.17 U_p: H{classical:.2f} against H{law.evaluate(Ip=0.5, omega=W, intensity_wcm2=I):.2f} "
                                       f"for hydrogen at 2e14 W/cm^2; at 1e12 W/cm^2 (Keldysh parameter above 1) the law "
                                       f"{'refuses' if refused else 'does not refuse'} the arguments"))
    # quantum_cutoff: the plateau knee of the undepleted SFA (Lewenstein model)
    from ..semiclassical.sfa import plateau_knee, sfa_dipole_response
    qc = get_law("quantum_cutoff")
    rows = []
    for I in (1.5e14, 2.0e14, 2.5e14, 3.0e14):
        r = sfa_dipole_response(_math.sqrt(I / AU), W, 0.5, n_cycles=8.0, pts_per_cycle=300, depletion=False)
        rows.append((I, float(plateau_knee(np.asarray(r["harmonics"]), np.asarray(r["spectrum"]))),
                     qc.evaluate(Ip=0.5, omega=W, intensity_wcm2=I)))
    worst = max(abs(k - n) for _, k, n in rows)
    out.append(ValidationResult(key, "quantum_cutoff_against_the_sfa", bool(worst <= 2.0), worst,
                                "the SFA's plateau knee within one harmonic (2 orders) of the law",
                                detail="hydrogen, 8-cycle sin^2 pulses at 800 nm without depletion (300 points per cycle): "
                                       + ", ".join(f"{I:.1e} W/cm^2 knee H{k:.2f} against H{n:.2f}" for I, k, n in rows)
                                       + "; the knee lies below the law's cutoff, as the plateau's last orders fall before it"))
    # saturation_rate: the rate at the computed saturation intensity (cycle-averaged ADK, 90 % depletion of sin^2 pulses)
    from scipy.optimize import brentq

    from ..propagation.driver_rzt import cycle_averaged_rate
    from ..semiclassical.clamp_theory import saturation_intensity
    au_t = 2.418884326585747e-17
    sr, dl = get_law("saturation_rate"), get_law("depletion_time_clamp")
    sat_rows, dc_rows = [], []
    for nc in (8.0, 32.0, 100.0):
        isat = saturation_intensity(0.5, W, nc, "adk")
        Ii = isat * np.array([0.995, 1.0, 1.005]) * 1e4
        w = cycle_averaged_rate(Ii, 0.5, W, "adk") * au_t
        slope = 2 * (_math.log(w[2]) - _math.log(w[0])) / (_math.log(Ii[2]) - _math.log(Ii[0]))
        wl = sr.evaluate(slope=slope, tau=nc * 2 * _math.pi / W)
        x = brentq(lambda f: _math.log(cycle_averaged_rate(np.array([f * isat * 1e4]), 0.5, W, "adk")[0] * au_t) - _math.log(wl), 0.3, 3.0)
        sat_rows.append((nc, isat, slope, x))
        dc_rows.append((nc, slope, dl.evaluate(slope=slope, field_ratio=1.2)))
    worst = max(abs(x - 1.0) * s * s / 2.0 for _, _, s, x in sat_rows)
    out.append(ValidationResult(key, "saturation_rate_at_the_computed_saturation", bool(worst <= 1.0),
                                max(abs(x - 1.0) for *_, x in sat_rows),
                                "the law's saturation intensity within 2/s^2 of the computed one (the Laplace approximation of "
                                "the pulse-integrated rate errs by O(1/s) in the rate, O(1/s^2) in the intensity)",
                                detail="hydrogen, cycle-averaged ADK, sin^2 pulses at 800 nm, tau the pulse duration: "
                                       + ", ".join(f"{nc:g} cycles: I_sat {isat:.4e} W/cm^2, slope s = {s:.2f}, the law's "
                                                   f"intensity {x:.4f} I_sat (tolerance {200 / s**2:.1f} %)" for nc, isat, s, x in sat_rows)))
    r7 = {p["key"]: p for p in _json.loads(_Path(_os.path.join(_os.path.dirname(__file__), "data", "long_runs/2026-10-09_native_tdse3d.json")).read_text())["r7_7"]["points"]}
    ref = {nc: (r7[f"H_800_{int(nc)}c_M1_adk"]["peak_envelope"]["c"], r7[f"H_800_{int(nc)}c_M1_adk"]["median"]["c"])
           for nc in (8.0, 32.0) if r7 and f"H_800_{int(nc)}c_M1_adk" in r7}
    c_dev = max((abs(c - x) for nc, _, c in dc_rows for x in ref.get(nc, ())), default=float("inf"))
    out.append(ValidationResult(key, "depletion_time_clamp_against_the_unbiased_c", bool(c_dev <= 0.3),
                                c_dev,
                                "the law's c within 0.3 of the native 3D TDSE runs' unbiased c of hydrogen, for both end measures "
                                "at 8 and 32 cycles",
                                detail="the depletion-time estimate (F_p/F_d = 1.2) with the local slope of the cycle-averaged ADK "
                                       "rate at I_sat: " + ", ".join(f"{nc:g} cycles c = {c:.3f} (s = {s:.2f})" for nc, s, c in dc_rows)
                                       + ("; the native 3D TDSE runs' unbiased c of hydrogen with ADK (peak envelope to median): "
                                          + ", ".join(f"{nc:g} cycles {a:.3f}-{b:.3f}" for nc, (a, b) in ref.items()) if ref else "")
                                       + "; the closed form estimates c to about 0.3 and does not resolve the end measure"))
    # ordering_error: the Husimi average of |alpha|^(2k) against the normally ordered moment, exactly (phase-space engine)
    from ..phasespace import squeezed_vacuum, squeezing_for_nbar
    oe = get_law("ordering_error")
    o_rows = []
    for k in (1, 2, 3):
        for nbar in (100.0, 1000.0):
            st = squeezed_vacuum(squeezing_for_nbar(nbar))
            pts, wq = st.quadrature("Q", k + 3)
            q_avg = float(np.sum(wq * np.abs(pts[:, 0]) ** (2 * k)))
            normal = float(np.real(st.normal_moment(k, k)))
            exact = q_avg / normal - 1.0
            o_rows.append((k, nbar, exact, oe.evaluate(k=k, nbar=nbar, state="bsv")))
    bad = [r for r in o_rows if abs(r[2] - r[3]) > 4.0 * r[0] ** 4 / r[1] ** 2]
    out.append(ValidationResult(key, "ordering_error_against_the_exact_husimi_average", not bad,
                                max(abs(e / l - 1.0) for _, _, e, l in o_rows),
                                "the leading term within k^4 / nbar^2 (four times the next order's scale) of the exact error",
                                detail="single-mode BSV: the Husimi average of |alpha|^(2k) (Gauss-Hermite quadrature, exact for "
                                       "polynomials) over the normally ordered <a^dag^k a^k> (Isserlis), minus one, against the law: "
                                       + ", ".join(f"k = {k}, nbar = {n:g}: {e:.5f} against {lv:.5f}" for k, n, e, lv in o_rows)))
    # collective_share and collective_share_pair: the explicit N-emitter Monte Carlo (one driver sample, fixed phases)
    from ..correlations.collective import (
        gain_from_pair,
        intrinsic_from_share,
        monte_carlo_emitters,
        shared_driver_intensity,
    )
    rng = np.random.default_rng(4)
    m = np.ones((1, 1), complex)
    s1, worst_z, worst_id, c_rows = 0.3, 0.0, 0.0, []
    for N, spread in ((5, 0.45 * np.pi), (8, None)):         # phases over 0.45 pi (F about 0.7) or random (F about 0)
        phases = rng.uniform(0, 2 * np.pi, N) if spread is None else np.linspace(0.0, spread, N)
        v = intrinsic_from_share(m, s1)
        mc = monte_carlo_emitters(m, v, phases, n_trials=200000, rng=np.random.default_rng(5 + N))
        th = shared_driver_intensity(m, v, n_emitters=N, F=mc["F"])
        z = float(np.max(np.abs(mc["mean"] - th["total"]) / mc["se"]))
        share_mc = float((mc["mean"][0] - N * N * gain_from_pair(N, mc["F"]) * np.abs(m[0, 0]) ** 2) / mc["mean"][0])
        law_pair = get_law("collective_share_pair").evaluate(s1=s1, n_emitters=N, F=mc["F"])
        law_gain = get_law("collective_share").evaluate(s1=s1, n_emitters=N, F=gain_from_pair(N, mc["F"]))
        worst_z = max(worst_z, z)
        worst_id = max(worst_id, abs(law_pair - law_gain), abs(float(th["share"][0]) - law_pair))
        c_rows.append((N, mc["F"], share_mc, law_pair))
    out.append(ValidationResult(key, "collective_share_against_the_n_emitter_monte_carlo", bool(worst_z < 4.0 and worst_id < 1e-12), worst_z,
                                "the Monte Carlo intensity within 4 standard errors of the three-part law; both parametrizations "
                                "and the decomposition agree to 1e-12",
                                detail=f"one driver sample, intrinsic share s1 = {s1}, emitters at fixed phases, 2e5 trials: "
                                       + ", ".join(f"N = {N}, F = {F:.3f}: Monte Carlo share {sm:.4f} against the law {sl:.4f}"
                                                   for N, F, sm, sl in c_rows)
                                       + f"; the largest pull {worst_z:.2f}, the largest difference between the forms {worst_id:.1e}"))
    # certification_ratio: the event count of casestudies.certification_criterion at vanishing signal
    from ..casestudies import certification_criterion
    cr = get_law("certification_ratio")
    cert_rows = []
    for rho, ks, kn in ((0.5, 0.0, 0.0), (2.0, 0.5, 1.0), (8.0, 1.0, 3.0)):
        N0 = certification_criterion([rho], squeezing_fraction=1e-4, signal_kurtosis=ks, noise_kurtosis=kn)["events"][0]
        Ninf = certification_criterion([1e9], squeezing_fraction=1e-4, signal_kurtosis=ks, noise_kurtosis=0.0)["events"][0]
        cert_rows.append((rho, ks, kn, float(N0 / Ninf), cr.evaluate(rho=rho, kappa_s=ks, kappa_n=kn)))
    worst = max(abs(a / b - 1.0) for *_, a, b in cert_rows)
    out.append(ValidationResult(key, "certification_ratio_is_the_small_signal_limit", bool(worst < 1e-3), worst,
                                "the ratio of the criterion's event counts at a 1e-4 reduction within 0.1 % of the law",
                                detail="N(rho)/N(rho -> infinity) of casestudies.certification_criterion (2 sigma, power 0.95) at "
                                       "squeezing fraction 1e-4: " + ", ".join(f"rho = {r:g}, kappa_s = {a:g}, kappa_n = {b:g}: {x:.5f} "
                                                                                f"against {y:.5f}" for r, a, b, x, y in cert_rows)))
    # clamp_level: the three-step form of the level against the native 3D TDSE runs' stored levels (single mode, dense
    # median end)
    cl = get_law("clamp_level")
    ips, omegas = {"H": 0.5, "Ar": 0.5792, "Xe": 0.4458}, {"800": 0.057, "1600": 0.0285}
    offsets = []
    for key7, p7 in sorted(r7.items()):
        if p7["modes"] != 1:
            continue
        atom, lam, cyc = key7.split("_")[:3]
        p = p7["median"]
        n_law = cl.evaluate(Ip=ips[atom], omega=omegas[lam], i_sat_wcm2=float(p["I_sat"]), mean_over_isat=0.5, c=float(p["c"]))
        offsets.append((key7, lam == "800" and cyc == "8c", float(p["clamp_level"]), n_law, float(p["clamp_level"]) - n_law))
    stated = [o for o in offsets if o[1]]
    ok = bool(stated) and all(5.0 <= o[4] <= 10.0 for o in stated)
    out.append(ValidationResult(key, "clamp_level_lies_below_the_stored_ends_by_the_end_offset", ok,
                                max((o[4] for o in stated), default=float("nan")),
                                "at 800 nm and 8 cycles the stored -25 dB levels lie 6-9 orders (+-1) beyond the law's three-step "
                                "level at the same c, the offset of the -25 dB end beyond N_c that the main text states",
                                detail="the native 3D TDSE runs' unbiased levels (dense median end, single mode) against the law at their own c "
                                       "and I_sat: " + ", ".join(f"{k}: H{lv:.1f} against H{n:.1f} ({o:+.1f})" for k, _, lv, n, o in offsets)
                                       + "; the offset grows with the wavelength (the Airy tail) and shrinks with the pulse length"))
    missing = sorted(set(list_laws()) - {"three_step_cutoff", "quantum_cutoff", "saturation_rate", "depletion_time_clamp",
                                         "ordering_error", "collective_share", "collective_share_pair", "certification_ratio",
                                         "clamp_level"})
    if missing:
        raise RuntimeError(f"laws without a check in the record scaling_laws: {missing}")
    return out


_register(BenchmarkDataset(
    key="theory_core", library_record=True,
    paper="ultrafastq: the theory core's identities as suite checks with evidence labels",
    year=2026, reference="the theory core's tests (tests/test_phase_space_core.py, tests/test_qo_core.py, ...)", doi="",
    platform="the phase-space states and their quadrature, the Moyal expansion, the positive-P route and the continued SFA, the "
             "harmonic mixture and the fluctuation operator, the field map, the certificates of uq, the open QED engine and the "
             "collective decomposition, each against a closed form or an exact limit computed in the run",
    quantities={}, missing_for_quantitative=["none: closed forms and exact limits of the library's own engines"]))


def _theory_core_validator() -> list:
    """The theory core's closed forms and exact limits (its tests, as suite checks)."""
    import math as _math

    import numpy as np

    from ..ensembles.ordering import antinormal_moment, normal_moment
    from ..phasespace import coherent, displaced_squeezed, squeezed_vacuum, squeezing_for_nbar, thermal
    from ..qo_core import FieldMap
    from ..theory.expansion import DerivativeSpec, hutchinson_laplacian, mode_laplacian, normal_order_average
    key, out = "theory_core", []
    # The Moyal series of a k-photon observable terminates and is exact (Husimi, single-mode BSV)
    worst, rows = 0.0, []
    for nbar in (0.5, 2.0, 5.0):
        sv = squeezed_vacuum(squeezing_for_nbar(nbar))
        for k in (1, 2, 3):
            res = normal_order_average(lambda a, k=k: (np.abs(a[:, 0]) ** 2) ** k, sv, "Q", order=k, method="quadrature", n_per_dim=16,
                                       spec=DerivativeSpec(rel_step=0.3, levels=3))
            rel = abs(res.value[0] / normal_moment("bsv", nbar, k) - 1.0)
            worst = max(worst, rel / {1: 1e-12, 2: 1e-11, 3: 1e-9}[k])
            rows.append((nbar, k, rel))
    out.append(ValidationResult(key, "moyal_series_terminates_for_k_photon_observables", bool(worst < 1.0), max(r for *_, r in rows),
                                "<:|alpha|^(2k):> from the Husimi average and k Moyal terms within 1e-12, 1e-11, 1e-9 (k = 1, 2, 3; the "
                                "rounding floor of nested differences)",
                                detail="single-mode BSV at nbar = 0.5, 2 and 5, Gauss-Hermite quadrature (16 nodes), three Richardson "
                                       "levels: largest relative deviations " + ", ".join(f"nbar {n:g}, k {k}: {r:.1e}" for n, k, r in rows)))
    th = thermal(3.0)
    res = normal_order_average(lambda a: np.abs(a[:, 0]) ** 4, th, "W", order=2, method="quadrature", n_per_dim=12,
                               spec=DerivativeSpec(rel_step=0.3, levels=3))
    dev = abs(res.value[0] - 2 * 3.0**2)
    out.append(ValidationResult(key, "wigner_series_reproduces_thermal_moments", bool(dev < 1e-9), dev, "<a^dag^2 a^2> = 2 nbar^2 within 1e-9",
                                detail=f"thermal light, nbar = 3: the Wigner average of |alpha|^4 with two Moyal terms gives {res.value[0]:.12f} "
                                       "against 18"))
    sv = squeezed_vacuum(squeezing_for_nbar(2.0))
    x, w = sv.quadrature("Q", 12)
    dev = abs(float((w * np.abs(x[:, 0]) ** 4).sum()) - antinormal_moment("bsv", 2.0, 2))
    out.append(ValidationResult(key, "husimi_quadrature_gives_the_antinormal_moment", bool(dev < 1e-9), dev, "within 1e-9",
                                detail="squeezed vacuum (nbar = 2): the Gauss-Hermite average of |alpha|^4 over its Husimi function "
                                       "against the closed-form antinormally ordered moment"))
    # Positive-P sampling reproduces normal moments; the continued SFA is real on the real section and holomorphic
    st = displaced_squeezed(1.3 + 0.4j, 0.5, 0.7)
    a, b = st.sample("P+", 400_000, np.random.default_rng(11))
    pulls = []
    for m_, n_ in ((1, 1), (0, 2), (1, 2), (2, 2)):
        est = b**m_ * a**n_
        pulls.append(abs(est.mean() - st.normal_moment(m_, n_)) / (est.std() / _math.sqrt(est.size)))
    out.append(ValidationResult(key, "positive_p_samples_reproduce_normal_moments", bool(max(pulls) < 4.5), float(max(pulls)),
                                "every moment within 4.5 standard errors",
                                detail="displaced squeezed state (alpha 1.3 + 0.4i, r 0.5, theta 0.7), 4e5 canonical positive-P samples: "
                                       "<a^dag^m a^n> for (m, n) = (1, 1), (0, 2), (1, 2), (2, 2) against the Isserlis closed forms, pulls "
                                       + ", ".join(f"{p:.2f}" for p in pulls)))
    from ..qo_core.adapters import sfa_positive_p_functional
    from ..semiclassical.sfa import sfa_dipole_response
    w0, nc = 0.057, 4.0
    T = nc * 2 * np.pi / w0
    fm = FieldMap(w0, T, (lambda t: np.sin(np.pi * np.clip(np.asarray(t, float) / T, 0, 1)) ** 2,), (0.01,), 0.0)
    F = sfa_positive_p_functional(fm, 0.5, w0, (3, 5, 7), n_cycles=nc, pts_per_cycle=120)
    al = np.array([[2.4 + 0.3j]])
    val = F(al, np.conj(al))[0]
    ref = sfa_dipole_response(fm.peak_field(al[0]), w0, 0.5, n_cycles=nc, pts_per_cycle=120, depletion=False, field_fn=fm.field_fn(al[0]))
    idx = np.searchsorted(ref["harmonics"], [3, 5, 7])
    real_dev = float(np.max(np.abs(val.real / ref["spectrum"][idx] - 1)))
    b0, h = np.array([[2.2 - 0.6j]]), 1e-4
    d_re = (F(al + h, b0) - F(al - h, b0)) / (2 * h)
    d_im = (F(al + 1j * h, b0) - F(al - 1j * h, b0)) / (2 * h)
    holo = float(np.max(np.abs(d_im - 1j * d_re) / np.abs(d_re)))
    out.append(ValidationResult(key, "continued_sfa_is_the_sfa_on_the_real_section", bool(real_dev < 1e-9), real_dev, "within 1e-9 (relative)",
                                detail="the SFA continued to complex fields (qo_core.adapters.sfa_positive_p_functional) at beta = alpha* "
                                       "against the SFA of the real field, H3-H7, 4-cycle pulse"))
    out.append(ValidationResult(key, "continued_sfa_is_holomorphic", bool(holo < 1e-6), holo, "Cauchy-Riemann within 1e-6 (relative)",
                                detail="dF/d(Im alpha) = i dF/d(Re alpha) by central differences (h = 1e-4) at a point off the real "
                                       "section: the continuation is analytic in alpha, as the positive-P route requires"))
    # The field map's real and complex fields agree on the real section
    fm2 = FieldMap(0.057, 8 * 2 * np.pi / 0.057, (lambda t: np.sin(np.pi * np.asarray(t) / (8 * 2 * np.pi / 0.057)) ** 2,), (0.01,), 0.3)
    al = np.array([1.5 - 0.7j])
    t = np.linspace(0, fm2.t_total, 101)
    dev = float(np.max(np.abs(fm2.complex_field_fn(al, np.conj(al))(t) - fm2.field_fn(al)(t))))
    out.append(ValidationResult(key, "field_map_complex_field_is_real_on_the_real_section", bool(dev < 1e-15), dev, "within 1e-15",
                                detail="FieldMap.complex_field_fn(alpha, alpha*) against field_fn(alpha) on 101 times (CEP 0.3)"))
    # The harmonic mixture is exact for a beam splitter; the fluctuation operator is its linearization
    from ..theory.harmonic_state import harmonic_mixture
    cc = 0.6 * np.exp(0.4j)
    R = np.array([[cc.real, -cc.imag], [cc.imag, cc.real]])
    err = 0.0
    for s_ in (coherent(1.5 - 0.5j), squeezed_vacuum(squeezing_for_nbar(2.0)), thermal(1.0)):
        exact = R @ (2 * s_.cov_real("W")) @ R.T + 0.5 * (1 - abs(cc) ** 2) * np.eye(2)
        for dec in ("W", "Q") + (("P",) if s_.is_positive("P") else ()):
            mix = harmonic_mixture(lambda a: (cc * a[:, 0])[:, None], s_, decomposition=dec, method="quadrature",
                                   spec=DerivativeSpec(rel_step=0.1, levels=2))
            err = max(err, float(np.abs(mix.total_covariance() - exact).max()))
    out.append(ValidationResult(key, "harmonic_mixture_is_exact_for_a_beam_splitter", bool(err < 1e-12), err, "within 1e-12",
                                detail="G = c alpha (c = 0.6 e^(0.4i)) for coherent, squeezed and thermal drivers, the W, Q (and P) "
                                       "decompositions with the local vacuum-cell correction against |c|^2 Sigma + (1 - |c|^2)/2"))
    # Hutchinson's trace estimator is exact for a Hessian diagonal in (x, y)
    rng = np.random.default_rng(5)
    D = np.diag(rng.normal(size=8))
    G = lambda al: np.einsum("ni,ij,nj->n", np.concatenate([al.real, al.imag], 1), D, np.concatenate([al.real, al.imag], 1))  # noqa: E731
    pts = rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))
    hh = np.full(5, 1e-2)
    dev = float(np.max(np.abs(hutchinson_laplacian(G, pts, hh, 4)[0] - mode_laplacian(G, pts, hh)[0])))
    out.append(ValidationResult(key, "hutchinson_laplacian_is_exact_for_a_diagonal_hessian", bool(dev < 1e-8), dev, "within 1e-8",
                                detail="a quadratic form diagonal in the 8 real coordinates of 4 modes: four Rademacher probes against the "
                                       "full stencil"))
    # A certificate converges on a known sequence and flags an exhausted schedule
    from ..uq import converge
    v, cert = converge(lambda n: 1 + 1 / n**2, "n", (2, 4, 8, 16, 32), 1e-2)
    _, cert2 = converge(lambda n: float(n), "n", (1, 2, 3), 0.5)
    ok = bool(cert.converged and abs(v - (1 + 1 / 1024)) < 1e-15 and not cert2.converged)
    out.append(ValidationResult(key, "certificates_converge_and_flag_exhausted_schedules", ok, abs(v - (1 + 1 / 1024)),
                                "1 + 1/n^2 certified at n = 32 to 1e-15; a linear sequence flagged unconverged",
                                detail=f"uq.converge: schedule {cert.schedule}, converged {cert.converged}; n -> n over (1, 2, 3): "
                                       f"converged {cert2.converged}"))
    # The open QED engine without jumps is the closed engine
    import ultrafastq.qedhhg as Q

    from ..open_systems.qed_adapter import OpenHarmonicQED
    qed = Q.HarmonicModeQED(Q.ModelAtom(Q.ElectronGrid(length=80.0, spacing=0.5)), cycles=1.0, dt=0.1, fock_cutoff=2)
    closed = qed.propagate(keep_state=True)
    tr = OpenHarmonicQED(qed).trajectories(2, rng=np.random.default_rng(0), keep_states=True)
    refs = closed["state"] / _math.sqrt(closed["norm"])
    dev = max(float(np.max(np.abs(s_ - refs))) for s_ in tr.conditioned["no_sink_final_states"])
    out.append(ValidationResult(key, "open_qed_without_jumps_is_the_closed_engine", bool(dev < 1e-12), dev, "within 1e-12",
                                detail="kappa = 0: the trajectories without a sink jump end in the closed engine's state (one cycle, "
                                       "Fock cutoff 2)"))
    # The collective decomposition against the explicit N-emitter Monte Carlo (fluctuating driver)
    from ..correlations.collective import monte_carlo_emitters, shared_driver_intensity
    rng = np.random.default_rng(4)
    m = (1.0 + 0.6 * rng.normal(size=(50, 2))) * np.exp(1j * 0.3 * rng.normal(size=(50, 2)))
    v_ = 0.4 * np.abs(m) ** 2
    pull = 0.0
    for N in (2, 5, 8):
        mc = monte_carlo_emitters(m, v_, rng.uniform(0, 2 * np.pi, N), n_trials=200000, rng=np.random.default_rng(5))
        th3 = shared_driver_intensity(m, v_, n_emitters=N, F=mc["F"])
        pull = max(pull, float(np.max(np.abs(mc["mean"] - th3["total"]) / mc["se"])))
    out.append(ValidationResult(key, "collective_decomposition_against_the_monte_carlo", bool(pull < 4.0), pull,
                                "within 4 standard errors",
                                detail="50 driver samples, emitters at random phases (N = 2, 5, 8), 2e5 trials: <I> = N E[v] + "
                                       "[N + N(N - 1)F] E|m|^2 against the explicit sum"))
    return out


_register(BenchmarkDataset(
    key="propagation_closed_forms", library_record=True,
    paper="ultrafastq: the driver pulse in a gas (diffraction, dispersion, Kerr, plasma, losses) and the (r, z, t) "
          "level of the harmonics",
    year=2026, reference="propagation.driver_rzt, propagation.rzt", doi="",
    platform="the envelope propagation of propagation.driver_rzt and the time-resolved sources of propagation.rzt against closed "
             "forms and exact limits computed in the run",
    quantities={}, missing_for_quantitative=["published pressure and length scans (MP) and an independent propagation code (IC)"]))


def _propagation_closed_forms_validator() -> list:
    """The propagated driver and the (r, z, t) level against closed forms and exact limits (the tests of
    tests/test_driver_propagation_rzt.py as suite checks)."""
    import numpy as np

    from ..propagation.driver_rzt import AU_INTENSITY_WM2, Gas, cycle_averaged_rate, propagate_driver
    from ..propagation.hankel import QDHT
    from ..strong_field.ionization_rates import adk_rate, instantaneous_rate
    key, out, ip, au_t = "propagation_closed_forms", [], 0.5792, 2.4188843265857e-17

    def gaussian(q, t, T0, I0=1e14, w0=None):
        radial = np.ones(q.n) if w0 is None else np.exp(-q.r**2 / w0**2)
        return (np.sqrt(I0) * radial[:, None] * np.exp(-t**2 / (2 * T0**2))[None, :]).astype(complex)
    # dispersion: a Gaussian pulse broadens to sqrt(5) T0 at two dispersion lengths, energy conserved
    q = QDHT(8, 5e-3)
    t = np.linspace(-400e-15, 400e-15, 1024)
    T0 = 20e-15
    gas = Gas(n2=0.0, k2=2e-26, plasma=False, losses=False)
    LD = T0**2 / gas.k2
    r = propagate_driver(gaussian(q, t, T0), t, q, np.linspace(0, 2 * LD, 101), gas, diffraction=False, kerr=False)
    I = np.abs(r["A"][0]) ** 2
    width = float(np.sqrt(2 * np.sum(I * t**2) / np.sum(I)))
    dev = abs(width / (T0 * np.sqrt(5)) - 1)
    de = abs(r["energy"][-1] / r["energy"][0] - 1)
    out.append(ValidationResult(key, "dispersion_broadens_a_gaussian_pulse_as_the_closed_form", bool(dev < 1e-5 and de < 1e-12), dev,
                                "the rms width within 1e-5 of sqrt(5) T0 at two dispersion lengths; energy within 1e-12",
                                detail=f"T0 = 20 fs, k2 = 2e-26 s^2/m, no diffraction or Kerr: width {width * 1e15:.4f} fs against "
                                       f"{T0 * np.sqrt(5) * 1e15:.4f} fs; energy change {de:.1e}"))
    # self-phase modulation: phase k n2 I L, amplitude unchanged
    T0, L = 20e-15, 0.01
    A0 = gaussian(q, t, T0, I0=5e17)
    r = propagate_driver(A0, t, q, np.linspace(0, L, 41), Gas(n2=1e-23, k2=0.0, plasma=False, losses=False), diffraction=False)
    expect = 2 * np.pi / 800e-9 * 1e-23 * np.abs(A0[0]) ** 2 * L
    m = np.abs(A0[0]) ** 2 > 1e-3 * np.max(np.abs(A0[0]) ** 2)
    dphi = float(np.max(np.abs(np.angle(r["A"][0] / A0[0] * np.exp(-1j * expect)))[m]))
    damp = float(np.max(np.abs(np.abs(r["A"]) - np.abs(A0))) / np.abs(A0).max())
    out.append(ValidationResult(key, "kerr_phase_is_self_phase_modulation", bool(dphi < 1e-10 and damp < 1e-10), dphi,
                                "the phase k n2 I L within 1e-10 rad and the amplitude unchanged within 1e-10",
                                detail="n2 = 1e-23 m^2/W, 5e17 W/m^2, 1 cm, no diffraction or dispersion"))
    # energy bookkeeping: conserved without losses, the ionization energy with losses
    q2 = QDHT(64, 400e-6)
    t2 = np.linspace(-120e-15, 120e-15, 192)
    A0 = gaussian(q2, t2, 30e-15 / (2 * np.sqrt(np.log(2))), I0=2e18, w0=100e-6)
    res = {}
    for losses in (False, True):
        g2 = Gas(n2=1e-24, k2=2e-29, rho_nt=2.5e24, Ip=ip, plasma=True, losses=losses)
        res[losses] = propagate_driver(A0, t2, q2, np.linspace(0, 2e-3, 101), g2)
    dE0 = abs(res[False]["energy"][0] - res[False]["energy"][-1]) / res[False]["energy"][0]
    dE1 = res[True]["energy"][0] - res[True]["energy"][-1]
    book = abs(dE1 / res[True]["ionization_energy"][-1] - 1)
    out.append(ValidationResult(key, "energy_is_conserved_and_ionization_is_booked", bool(dE0 < 1e-10 and book < 1e-3), book,
                                "without losses the energy within 1e-10; with losses its decrease within 0.1 % of the ionization energy",
                                detail=f"argon at 0.1 bar, 2e18 W/m^2, 30 fs, w0 = 100 um, 2 mm with Kerr, dispersion and plasma: "
                                       f"relative change {dE0:.1e} without losses; with losses the energy falls by "
                                       f"{dE1 / res[True]['energy'][0]:.2e} of its value, the ionization takes {res[True]['ionization_energy'][-1] / res[True]['energy'][0]:.2e}"))
    # the cycle-averaged rates: ADK tends to the tunnelling closed form; PPT equals the flat-top pulse average
    devs = []
    for Iw in (3e17, 1e18, 3e18):
        E = np.sqrt(Iw / AU_INTENSITY_WM2)
        avg = cycle_averaged_rate(np.array([Iw]), ip, 0.057, "adk_s", n_phase=4096)[0] * au_t
        cf = np.sqrt(3 * E / (np.pi * (2 * ip) ** 1.5)) * adk_rate(E, ip)
        devs.append((abs(avg / cf - 1), E / (2 * ip) ** 1.5))
    ok = all(d < 0.8 * x for d, x in devs) and devs[0][0] < devs[1][0] < devs[2][0]
    out.append(ValidationResult(key, "cycle_averaged_adk_tends_to_the_tunnelling_closed_form", bool(ok), devs[0][0],
                                "the deviation below 0.8 E/(2 Ip)^(3/2) and falling with the field",
                                detail="sqrt(3 E / (pi (2 Ip)^(3/2))) W_ADK(E): " + ", ".join(f"{d:.4f} at E/(2Ip)^1.5 = {x:.3f}" for d, x in devs)))
    worst = 0.0
    for I_wcm2 in (1e14, 2e14):
        E = np.sqrt(I_wcm2 / 3.50944758e16)
        tt = np.linspace(0, 40 * 2 * np.pi / 0.057, 40 * 512, endpoint=False)
        ref = np.mean(instantaneous_rate(E * np.cos(0.057 * tt), ionization_potential=ip, omega=0.057, model="ppt_p")[5 * 512:-5 * 512])
        avg = cycle_averaged_rate(np.array([I_wcm2 * 1e4]), ip, 0.057, "ppt_p", n_phase=1024)[0] * au_t
        worst = max(worst, abs(avg / ref - 1))
    out.append(ValidationResult(key, "cycle_averaged_ppt_is_the_flat_top_average", bool(worst < 1e-4), worst, "within 1e-4",
                                detail="argon (ppt_p) at 1e14 and 2e14 W/cm^2: the cycle average against the rate averaged over a "
                                       "40-cycle flat top"))
    # the (r, z, t) level: the source phase follows q times the Gouy phase of the driver
    from ..propagation.rzt import macroscopic_hhg_rzt
    w0, lam = 50e-6, 800e-9
    b = 2 * np.pi / lam * w0**2
    r2 = macroscopic_hhg_rzt(I_peak_wcm2=1.5e14, w0=w0, jet_length=0.2 * b, pressure_bar=1e-6, driver="gaussian", n_r=8, n_z=10, n_t=65,
                             pts_per_cycle=120, orders=np.array([13, 17]))
    zm = 0.5 * (r2["z"][1:] + r2["z"][:-1])
    slopes = []
    for j, qq in enumerate(r2["orders"]):
        slope = np.polyfit(zm, np.unwrap(np.angle(r2["sources"][j, :, 0])), 1)[0]
        slopes.append(abs(slope / (-2 * qq / b) - 1))
    out.append(ValidationResult(key, "rzt_source_phase_follows_q_times_the_gouy_phase", bool(max(slopes) < 0.03), float(max(slopes)),
                                "the on-axis slope within 3 % of -2q/b near the focus",
                                detail="Gaussian driver, w0 = 50 um, a jet of 0.2 b at 1e-6 bar, H13 and H17: relative deviations "
                                       + ", ".join(f"{x:.4f}" for x in slopes)))
    return out


CORE_VALIDATORS = {"consistency_matrix": _consistency_matrix_validator, "scaling_laws": _scaling_laws_validator,
                   "theory_core": _theory_core_validator, "propagation_closed_forms": _propagation_closed_forms_validator}

_MODELS = "chosen: the library's levels against each other at the parameters of the cell (hierarchy.consistency)"
_LAWS = "chosen: a law of theory.laws inside its domain against the library's model computed in the run"
_CORE = "n/a"
CORE_META = {
    ("propagation_closed_forms", "dispersion_broadens_a_gaussian_pulse_as_the_closed_form"): dict(kind="analytic", parameter_source=_CORE),
    ("propagation_closed_forms", "kerr_phase_is_self_phase_modulation"): dict(kind="analytic", parameter_source=_CORE),
    ("propagation_closed_forms", "energy_is_conserved_and_ionization_is_booked"): dict(kind="analytic", parameter_source=_CORE),
    ("propagation_closed_forms", "cycle_averaged_adk_tends_to_the_tunnelling_closed_form"): dict(kind="analytic", parameter_source=_CORE),
    ("propagation_closed_forms", "cycle_averaged_ppt_is_the_flat_top_average"): dict(kind="analytic", parameter_source=_CORE),
    ("propagation_closed_forms", "rzt_source_phase_follows_q_times_the_gouy_phase"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "moyal_series_terminates_for_k_photon_observables"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "wigner_series_reproduces_thermal_moments"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "husimi_quadrature_gives_the_antinormal_moment"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "positive_p_samples_reproduce_normal_moments"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "continued_sfa_is_the_sfa_on_the_real_section"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "continued_sfa_is_holomorphic"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "field_map_complex_field_is_real_on_the_real_section"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "harmonic_mixture_is_exact_for_a_beam_splitter"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "hutchinson_laplacian_is_exact_for_a_diagonal_hessian"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "certificates_converge_and_flag_exhausted_schedules"): dict(kind="arithmetic", parameter_source=_CORE),
    ("theory_core", "open_qed_without_jumps_is_the_closed_engine"): dict(kind="analytic", parameter_source=_CORE),
    ("theory_core", "collective_decomposition_against_the_monte_carlo"): dict(kind="signature", parameter_source="chosen: 50 random driver samples and emitter phases"),
    ("scaling_laws", "three_step_cutoff_from_classical_returns"): dict(kind="analytic", parameter_source="closed form: the classical return energy of electrons born at rest"),
    ("scaling_laws", "quantum_cutoff_against_the_sfa"): dict(kind="signature", parameter_source=_LAWS + " (the undepleted SFA)"),
    ("scaling_laws", "saturation_rate_at_the_computed_saturation"): dict(kind="signature", parameter_source=_LAWS + " (cycle-averaged ADK, 90 % depletion)"),
    ("scaling_laws", "depletion_time_clamp_against_the_unbiased_c"): dict(kind="signature", parameter_source=_LAWS + " (the native 3D TDSE runs' unbiased c)"),
    ("scaling_laws", "ordering_error_against_the_exact_husimi_average"): dict(kind="analytic", parameter_source="closed form: Gaussian moments of squeezed vacuum (Isserlis) and exact quadrature"),
    ("scaling_laws", "collective_share_against_the_n_emitter_monte_carlo"): dict(kind="signature", parameter_source=_LAWS + " (the explicit N-emitter Monte Carlo)"),
    ("scaling_laws", "certification_ratio_is_the_small_signal_limit"): dict(kind="analytic", parameter_source="closed form: the event count of the variance test (casestudies.certification_criterion)"),
    ("scaling_laws", "clamp_level_lies_below_the_stored_ends_by_the_end_offset"): dict(kind="signature", parameter_source=_LAWS + " (the native 3D TDSE runs' unbiased levels; the end offset stated in the main text)"),
    ("consistency_matrix", "1d_3d_ends"): dict(kind="signature", parameter_source=_MODELS + "; the stored native 3D runs"),
    ("consistency_matrix", "tdse1d_3d_peaks"): dict(kind="signature", parameter_source=_MODELS + "; the stored native 3D runs"),
    ("consistency_matrix", "sfa_ppt_exact_3d_peaks"): dict(kind="signature", parameter_source=_MODELS + "; the stored native 3D runs"),
    ("consistency_matrix", "sfa_3d_ends"): dict(kind="signature", parameter_source=_MODELS + "; the SFA computed in the run"),
    ("consistency_matrix", "thin_jet_rz"): dict(kind="signature", parameter_source=_MODELS + "; both models computed in the run"),
    ("consistency_matrix", "thin_target_propagation"): dict(kind="signature", parameter_source=_MODELS + "; Parseval in the thin limit"),
    ("consistency_matrix", "gamma_pdc_moments"): dict(kind="signature", parameter_source=_MODELS + "; both at Spasibko et al.'s measured g2 = 2.97"),
    ("consistency_matrix", "orbit_sfa_c_peak_envelope_16_32"): dict(kind="signature", parameter_source=_MODELS + "; the target of 5 % rms against the native 3D TDSE runs' unbiased c (docs/clamp_theory.py)"),
    ("consistency_matrix", "orbit_sfa_c_peak_envelope_8"): dict(kind="signature", parameter_source=_MODELS + "; the target of 5 % rms against the native 3D TDSE runs' unbiased c (docs/clamp_theory.py)"),
    ("consistency_matrix", "orbit_sfa_c_dense_8"): dict(kind="signature", parameter_source=_MODELS + "; the target of 5 % rms against the native 3D TDSE runs' unbiased c (docs/clamp_theory.py)"),
}
