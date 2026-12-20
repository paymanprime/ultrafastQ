# SPDX-License-Identifier: MIT
"""Validation suite: run ultrafastQ models against the benchmark records.

Each registered benchmark has a validator that chains the library's own
forward models and compares against the dataset's recorded values and
qualitative claims. :func:`run_validation_suite` executes any subset and
returns structured results — the executable form of the library's
"every feature ships with benchmark anchors" philosophy.

Validators use ONLY public library functions, so a passing suite
certifies the installed library end-to-end (models + conventions), not
just isolated formulas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .datasets import get_benchmark

KINDS = ("analytic", "arithmetic", "reference", "reproduction", "quantitative", "summary", "synthetic", "inference",
         "calibrated", "signature")
"""Classification of validation checks.

``analytic``
    A closed-form identity or limit stated in the paper is reproduced
    numerically (e.g. Wigner values, Mathieu gap width, Poisson tails).
    Tests the implementation, not the physics of the experiment.
``summary``
    An aggregate statistic (χ², pulls) over quantitative points that are
    already counted individually; it is not an additional measurement.
``synthetic``
    Recovery of a known parameter from synthetic data (an estimator check
    against a published exponent), not a comparison with measured data.
``reference``
    Comparison with tabulated reference data (refractivities, cross
    sections), or a relation evaluated between values transcribed from the
    paper itself.  Where the library's constants were transcribed from the
    same table the residual is zero by construction and the check verifies
    the transcription; where both sides of a relation are measured numbers
    no library model enters, which is why such a check is not counted as a
    quantitative reproduction.
``reproduction``
    Numerical reproduction of a published *simulation* result (e.g. the
    retrieved phases of a streaking retrieval) with the paper's inputs.
``quantitative``
    A value of a model compared with a measured value and its uncertainty;
    a residual and a pull are reported.  The check's parameter source says
    whether the value is a prediction with the paper's stated parameters or
    belongs to a model whose parameters are fitted to the same data
    (``fitted: ...``); :func:`~ultrafastq.benchmarks.suite_counts` counts
    the two apart.
``inference``
    The measured value is used to *infer* a parameter the record lacks
    (e.g. the first-stage gain of an SU(1,1) interferometer); the check
    passes if a physical solution exists.  Not a validation.
``calibrated``
    A preset was fitted to the measured numbers; the check verifies the
    reproducibility of the fit, not a prediction.
``signature``
    A qualitative signature of the paper is reproduced with freely chosen
    parameters (thresholds, inequalities, monotonic trends).
"""


@dataclass
class ValidationResult:
    benchmark: str
    check: str
    passed: bool
    computed: float
    expected: str
    detail: str = ""
    kind: str = ""                       # one of KINDS (filled from _CHECK_META)
    measured: Optional[float] = None     # published value when numeric
    uncertainty: Optional[float] = None  # published uncertainty when stated
    unit: str = ""
    parameter_source: str = ""           # "paper" | "chosen" | "fitted" | "n/a"
    note: str = ""
    provenance: str = ""                 # "peer-reviewed" | "preprint" (from the record's reference)
    certificate: Optional[dict] = None   # the convergence certificate of an expensive result (certificate_policy)

    @property
    def residual(self) -> Optional[float]:
        """``computed − measured`` when a measured value is recorded."""
        if self.measured is None:
            return None
        return float(self.computed - self.measured)

    @property
    def pull(self) -> Optional[float]:
        """Residual in units of the recorded uncertainty."""
        if self.measured is None or not self.uncertainty:
            return None
        return float((self.computed - self.measured) / self.uncertainty)


def _theidel_validator() -> list[ValidationResult]:
    """Displaced squeezing, CS violation, low Schmidt number — from the
    joint harmonic-comb state (gaussian_multimode)."""
    from ..expdesign import cauchy_schwarz_witness, schmidt_mode_decomposition
    from ..gaussian_multimode import cross_g2, intensity_covariance, joint_harmonic_state

    ds = get_benchmark("theidel2024")
    omega = 0.057
    t = np.linspace(0, 15 * 2 * np.pi / omega, 30000)
    d = (np.sin(np.pi * t / t[-1]) ** 2
         * (np.cos(omega * t) + 0.08 * np.cos(3 * omega * t)
            + 0.03 * np.cos(5 * omega * t)))
    ws = [omega, 3 * omega, 5 * omega]
    joint = joint_harmonic_state(d, t, ws, coupling=1.5e-4)

    out = []
    # displaced squeezed: bright carrier + sub-vacuum minor axis
    red = joint.reduced_single(0)
    vmin = float(np.linalg.eigvalsh(red.cov)[0])
    bright = float(np.linalg.norm(red.mean))
    out.append(ValidationResult(
        "theidel2024", "displaced_squeezed_state",
        passed=bool(vmin < 0.5 and bright > 0.01),
        computed=vmin, expected="minor-axis variance < 0.5 with "
        "nonzero displacement",
        detail=f"|mean|={bright:.4f}"))

    # Cauchy-Schwarz: the rank-one displaced-squeezed joint state sits exactly at the classical boundary (one
    # squeezed supermode: cross-correlations equal auto-correlations), so it cannot reproduce the violation of the
    # paper; the violation needs multi-pathway pair structure, reproduced with the Mollow-pair (rank-two) comb
    g = cross_g2(joint, 0, 1)
    cs = cauchy_schwarz_witness(g["g2_auto_i"], g["g2_auto_j"], g["g2_cross"])
    out.append(ValidationResult(
        "theidel2024", "rank_one_state_at_cauchy_schwarz_boundary",
        passed=bool(abs(cs["margin"]) < 1e-9 and not cs["violated"]),
        computed=float(cs["margin"]), expected=0.0, uncertainty=1e-9,
        detail="signed margin g2_12 - sqrt(g2_11 g2_22) of the rank-one joint state; not reported as a violation"))
    from ..resonant_hhg_entangler import mollow_pair_state
    mol = mollow_pair_state([11, 13, 15, 17, 19])
    mol_state = mol if hasattr(mol, "cov") else mol["state"]
    gm = cross_g2(mol_state, 0, 5)
    csm = cauchy_schwarz_witness(gm["g2_auto_i"], gm["g2_auto_j"], gm["g2_cross"])
    thr = ds.quantities["cs_ratio_min"]["value"]
    out.append(ValidationResult(
        "theidel2024", "cauchy_schwarz_violation_multipath",
        passed=bool(csm["violated"] and csm["ratio"] > thr),
        computed=float(csm["ratio"]), expected=f"ratio > {thr} with a margin above round-off",
        detail=f"rank-two pair structure of the resonant-medium engine (Mollow pairs), margin {csm['margin']:.3f}: it "
               "shows that a violation needs more than one squeezed supermode, and is not a model of the gas-HHG source "
               "of this record"))

    # low-dimensional multimode structure (excess covariance)
    C = intensity_covariance(joint, subtract_shot_noise=True)
    K = schmidt_mode_decomposition(C + 1e-30 * np.eye(3))[
        "schmidt_number"]
    kmax = ds.quantities["schmidt_number_max"]["value"]
    out.append(ValidationResult(
        "theidel2024", "low_schmidt_number",
        passed=bool(K < kmax),
        computed=float(K), expected=f"K < {kmax}",
        detail="excess-covariance supermode count of the rank-one state, K = 1 by construction (one squeezed supermode, "
               "Bloch-Messiah rank one): it verifies the supermode counting against the record's bound, not the experiment"))
    return out


def _rasputnyi_validator() -> list[ValidationResult]:
    """BSV driver statistics and heavy-tailed harmonic response."""
    from ..states import intensity_distribution
    from ..states.core import multimode_bsv_pn

    ds = get_benchmark("rasputnyi2024")
    out = []

    # driver g2 = 3 (single-mode BSV)
    p = multimode_bsv_pn(20.0, 1, 2000)
    n = np.arange(len(p))
    nbar = float(np.sum(n * p))
    g2 = float(np.sum(n * (n - 1) * p) / nbar**2)
    tgt = ds.quantities["driver_g2"]["value"]
    out.append(ValidationResult(
        "rasputnyi2024", "bsv_driver_g2",
        passed=bool(abs(g2 - tgt) < 0.15),
        computed=g2, expected=f"{tgt} +- 0.15",
        detail="single-mode BSV photon statistics"))

    # heavy-tailed intensity: P(I > 5 <I>) far above coherent
    I, P = intensity_distribution("bsv", 1.0, n_points=3000,
                                  i_max_factor=30.0)
    tail_bsv = float(np.trapezoid(P[I > 5.0], I[I > 5.0]))
    out.append(ValidationResult(
        "rasputnyi2024", "heavy_intensity_tail",
        passed=bool(tail_bsv > 1e-3),
        computed=tail_bsv, expected="P(I > 5<I>) > 1e-3 "
        "(coherent: ~0)",
        detail="shot-to-shot span ~0 to "
        f"{ds.quantities['photon_number_span_max']['value']:.0e} "
        "photons/pulse"))

    # harmonics inherit super-Poissonian statistics: in the ensemble
    # picture the harmonic yield Y ~ I^p over the driver P(I), so
    # g2_harmonic = <Y^2>/<Y>^2 - hugely bunched for BSV
    p_nl = 5.0
    Y = I**p_nl
    m1 = float(np.trapezoid(P * Y, I))
    m2 = float(np.trapezoid(P * Y**2, I))
    g2_h = m2 / m1**2
    out.append(ValidationResult(
        "rasputnyi2024", "super_poissonian_harmonics",
        passed=bool(g2_h > 3.0),
        computed=g2_h,
        expected="harmonic g2 >> 1 under BSV drive (I^5 ensemble)",
        detail="intensity-ensemble propagation of driver statistics"))
    # the reference's superbunching mechanism, Husimi recipe and power scaling (arXiv:2403.15337 / Nat. Phys. 20, 1960)
    from ..qhhg.bsv_solid_hhg import (
        RASPUTNYI,
        bsv_husimi_average,
        damage_statistics,
        effective_exponent,
        enhancement_factor,
        joint_photon_distribution,
        photon_number_span,
        recover_exponent,
        superbunching,
        thermal_bunching,
    )
    dfac = [float(np.prod(np.arange(1, 2 * n, 2))) for n in (2, 3, 4, 5, 6)]
    dev_sb = max(abs(superbunching(n) / d - 1) for n, d in zip((2, 3, 4, 5, 6), dfac))
    ok_sb = dev_sb < 1e-9 and abs(superbunching(3) - 15) < 1e-9 and abs(superbunching(5) - 945) < 1e-9 and abs(thermal_bunching(5) - 120) < 1e-9
    out.append(ValidationResult(
        "rasputnyi2024", "superbunching_matches_the_double_factorial", passed=bool(ok_sb), computed=float(superbunching(5)),
        expected=945.0,
        detail="g(n) of single-mode BSV equals (2n-1)!! for n = 2..6, the reference's 15 at n = 3 and 945 at n = 5, against n! for thermal light"))
    dev_h = max(abs(bsv_husimi_average(lambda i, p=p: i**p, 1.0) / enhancement_factor(p) - 1) for p in (3.0, 3.4, 5.0))
    out.append(ValidationResult(
        "rasputnyi2024", "husimi_average_equals_the_moment_enhancement", passed=bool(dev_h < 1e-6), computed=float(dev_h),
        expected=0.0,
        detail="the reference's Eq. (6)-(7) quadrature over the Husimi function reproduces <I^p>/<I>^p for p = 3, 3.4 and 5"))
    exps = {p: effective_exponent(p) for p in (3.0, 4.0, 5.0)}
    sat = effective_exponent(5.0, saturation_intensity=2.0, mean_intensities=(1.0, 2.0, 4.0))
    ok_e = max(abs(v - k) for k, v in exps.items()) < 1e-5 and sat < 3.0
    out.append(ValidationResult(
        "rasputnyi2024", "bsv_averaging_preserves_the_power_law_exponent", passed=bool(ok_e),
        computed=float(max(abs(v - k) for k, v in exps.items())), expected=0.0,
        detail=f"averaging over the BSV statistics multiplies the yield but leaves the exponent, so the measured exponents are the material's; a response saturating at 2 TW/cm2 fits {sat:.2f} instead of 5"))
    ceiling = (enhancement_factor(RASPUTNYI["exponent_h6_both"]), enhancement_factor(5.0))
    lo, hi = RASPUTNYI["enhancement_range"]
    out.append(ValidationResult(
        "rasputnyi2024", "measured_enhancement_is_below_the_statistical_ceiling", passed=bool(hi <= ceiling[0] < ceiling[1]),
        computed=float(ceiling[0]), expected="5-15 measured, ceiling >= 15",
        detail=f"the statistical ceiling is {ceiling[0]:.0f} at the measured exponent 3.4 and {ceiling[1]:.0f} at 5, against the {lo:.0f}-{hi:.0f} times enhancement measured for harmonics 4 to 7"))
    coh = photon_number_span("coherent")["relative_width"]
    bsv = photon_number_span("bsv")["max_over_mean"]
    rec = recover_exponent(joint_photon_distribution(5.0))
    ok_span = coh < 1e-6 and bsv >= 10 and abs(rec - 5.0) < 1e-3
    out.append(ValidationResult(
        "rasputnyi2024", "one_bsv_measurement_spans_the_whole_power_dependence", passed=bool(ok_span), computed=float(rec),
        expected=5.0,
        detail=f"the driver's photon number reaches {bsv:.0f} times its mean, so a single joint distribution returns the exponent, while a coherent beam of 2e12 photons covers a relative range of {coh:.1e}"))
    dmg = damage_statistics()
    out.append(ValidationResult(
        "rasputnyi2024", "rare_events_reach_beyond_the_damage_threshold", passed=bool(0.01 < dmg["fraction_above_reach"] < 0.1 and dmg["coherent_above_threshold"] == 0.0),
        computed=float(dmg["fraction_above_reach"]), expected="a few per cent above 10 TW/cm2",
        detail=f"{100 * dmg['fraction_above_reach']:.1f}% of BSV shots exceed 10 TW/cm2 and one in {dmg['shots_between']:.1f} exceeds the 3 TW/cm2 damage threshold, while the mean intensity stays below it"))
    return out


def _heimerl_validator() -> list[ValidationResult]:
    from .protocols import PROTOCOLS, judge  # the criteria of the registered protocol
    """Extreme electron-number events under BSV drive."""
    from ..theory import bsv_photoemission_statistics

    ds = get_benchmark("heimerl2024")
    q = ds.quantities
    res = bsv_photoemission_statistics(
        "bsv", mean_electrons=q["mean_electrons"]["value"],
        nonlinearity_order=int(q["nonlinearity_order"]["value"]))
    out = [ValidationResult(
        "heimerl2024", "extreme_event_probability",
        passed=bool(res["p_extreme"] > q["p_extreme_bsv_min"]["value"]),
        computed=float(res["p_extreme"]),
        expected=f"P(>= {q['extreme_threshold']['value']} e-) > "
        f"{q['p_extreme_bsv_min']['value']:.0e}",
        detail="BSV heavy tail at 0.27 mean electrons")]
    out.append(ValidationResult(
        "heimerl2024", "poissonian_contrast",
        passed=bool(res["p_extreme_poisson"] < 1e-40
                    and res["p_extreme"] / max(res["p_extreme_poisson"],
                                               1e-300) > 1e30),
        computed=float(res["p_extreme_poisson"]),
        expected="coherent-drive tail < 1e-40 (>30 orders below BSV)",
        detail="driver statistics imprint on matter"))
    out.append(ValidationResult(
        "heimerl2024", "electron_bunching",
        passed=bool(res["g2_electrons"] > 2.0),
        computed=float(res["g2_electrons"]),
        expected="electron g2 >> 1 under BSV",
        detail=""))
    # the reference's headline extreme event and the imprinting mechanism (arXiv:2307.14153 / Nat. Phys. 20, 945)
    from ..expdata.nanotip_bsv_emission import (
        HEIMERL,
        electron_distribution,
        electron_statistics,
        imprinted_g2,
        mode_tailoring,
        poisson_log10_tail,
        tail_probability,
    )
    log_like = poisson_log10_tail(HEIMERL["mean_electrons"], HEIMERL["max_electrons"])
    out.append(ValidationResult(
        "heimerl2024", "extreme_event_poisson_likelihood", passed=bool(abs(log_like + 128.0) < 0.5),
        computed=float(log_like), expected=-128.0,
        detail=f"log10 P(N >= {HEIMERL['max_electrons']} | mean {HEIMERL['mean_electrons']}) = {log_like:.1f} for Poissonian counts, the reference's 10^-128"))
    devs = []
    for order in (3, 4):
        d = electron_distribution(order=order, n_modes=1, n_max=2000, n_grid=20001)
        devs.append(abs(electron_statistics(d)["g2"] / imprinted_g2(order) - 1))
    out.append(ValidationResult(
        "heimerl2024", "photon_statistics_is_imprinted_on_the_electrons", passed=bool(max(devs) < 0.02),
        computed=float(max(devs)), expected=0.0,
        detail="compound electron bunching against Gamma(k + 2n)Gamma(k)/Gamma(k + n)^2 for orders 3 and 4 under single-mode BSV"))
    mt = mode_tailoring(threshold=30, modes=(1, 4, 16))
    tails = mt["tail"]
    ok_mode = tails[0] > tails[1] > tails[2] and mt["g2"][0] > mt["g2"][1] > mt["g2"][2]
    out.append(ValidationResult(
        "heimerl2024", "mode_number_tailors_the_electron_distribution", passed=bool(ok_mode),
        computed=float(tails[0] / tails[2]), expected="falling with the mode number",
        detail=f"P(N >= 30) = {tails[0]:.1e}, {tails[1]:.1e}, {tails[2]:.1e} at 1, 4 and 16 BSV modes, with the bunching falling from {mt['g2'][0]:.0f} to {mt['g2'][2]:.1f}"))
    d_bsv = electron_distribution(order=4, n_modes=1, n_max=2000, n_grid=20001)
    ratio = tail_probability(d_bsv, 30) / max(mt["poisson_tail"], 1e-300)
    out.append(ValidationResult(
        "heimerl2024", "coherent_light_cannot_reach_the_extreme_events", passed=bool(ratio > 1e40),
        computed=float(ratio), expected="> 1e40",
        detail=f"P(N >= 30) is {tail_probability(d_bsv, 30):.1e} under single-mode BSV against {mt['poisson_tail']:.1e} for Poissonian counts of the same mean"))
    # reproduction of the measured electron-number statistics (moments of the Source Data of Figs. 2a and 3a)

    from ..expdata.electron_statistics import fit_fano_extension, fit_nonlinearity, tail_probability_model
    from ..expdata.uqdata import heimerl_rows
    mom = heimerl_rows()                    # the uqdata dataset
    co = [r for r in mom if r["kind"] == "coherent"]
    bs = [r for r in mom if r["kind"] == "bsv"]
    kc, sc = fit_nonlinearity([r["E_p_nJ"] for r in co], [r["mean"] for r in co], [r["mean_se"] for r in co])
    kb, sb = fit_nonlinearity([r["E_p_nJ"] for r in bs], [r["mean"] for r in bs], [r["mean_se"] for r in bs])
    out.append(ValidationResult("heimerl2024", "coherent_nonlinearity_order", passed=judge(PROTOCOLS["heimerl2024"], "coherent_nonlinearity_order", model=kc, measured=4.4, sigma=np.hypot(0.3, sc))[0], computed=kc,
                                expected="published 4.4 +- 0.3", detail=f"slope of ln(mean electrons) against ln(pulse energy) over 8 coherent energies, {kc:.2f} +- {sc:.2f}"))
    out.append(ValidationResult("heimerl2024", "bsv_nonlinearity_order", passed=judge(PROTOCOLS["heimerl2024"], "bsv_nonlinearity_order", model=kb, measured=4.0, sigma=np.hypot(0.3, sb))[0], computed=kb,
                                expected="published 4.0 +- 0.3", detail=f"slope over 6 BSV energies, {kb:.2f} +- {sb:.2f}"))
    mu_b = [r["mean"] for r in bs]
    f_b = [r["var_over_mean"] for r in bs]
    e_b = [r["var_over_mean_se"] for r in bs]
    base = fit_fano_extension(mu_b, f_b, e_b, kb, "none")
    # laser-energy noise allowed by the coherent Fano factors (F - 1 = mu k^2 sigma^2 above five electrons)
    sig_e = float(np.mean([np.sqrt(max(r["var_over_mean"] - 1, 0) / r["mean"]) / kc for r in co if r["mean"] > 5]))
    noise = fit_fano_extension(mu_b, f_b, e_b, kb, "none", energy_noise=sig_e)
    bg = fit_fano_extension(mu_b, f_b, e_b, kb, "background")
    sat = fit_fano_extension(mu_b, f_b, e_b, kb, "yield_saturation")
    hit = fit_fano_extension(mu_b, f_b, e_b, kb, "multi_hit")
    out.append(ValidationResult("heimerl2024", "bsv_fano_chi2_one_mode_number", passed=bool(base["p_value"] > 0.05), computed=float(base["chi2"]),
                                expected="p > 0.05 (one parameter, six Fano factors): gamma-mixed Poisson with one mode number",
                                detail=f"chi2 = {base['chi2']:.1f} for {base['dof']} degrees of freedom (p = {base['p_value']:.3f}), M = {base['n_modes']:.1f}: "
                                f"rejected at the 1% level; laser-energy noise of {100 * sig_e:.1f}% (from the coherent Fano factors) gives "
                                f"{noise['chi2']:.1f}, and a Poissonian background goes to zero ({bg['chi2']:.1f} for {bg['dof']})"))
    for r, pred, pull in zip(bs, sat["predicted_fano"], sat["pulls"]):
        out.append(ValidationResult("heimerl2024", f"bsv_fano_{r['E_p_nJ']:g}nJ", passed=judge(PROTOCOLS["heimerl2024"], f"bsv_fano_{r['E_p_nJ']:g}nJ", model=pull, measured=0.0, sigma=1.0)[0], computed=float(pred),
                                    expected=f"measured {r['var_over_mean']:.3f} +- {r['var_over_mean_se']:.3f}",
                                    detail=f"Fano factor of the electron number with the yield compressing above {sat['parameter']:.0f} electrons; "
                                    f"M = {sat['n_modes']:.1f} and the compression fitted to the six energies, k = {kb:.2f}"))
    out.append(ValidationResult("heimerl2024", "bsv_fano_chi2", passed=judge(PROTOCOLS["heimerl2024"], "bsv_fano_chi2", p_value=sat["p_value"])[0], computed=float(sat["chi2"]),
                                expected="p > 0.05 (two parameters, six Fano factors)",
                                detail=f"yield compressing above {sat['parameter']:.0f} electrons: chi2 = {sat['chi2']:.1f} for {sat['dof']} (p = {sat['p_value']:.2f}), "
                                f"M = {sat['n_modes']:.1f}; multi-hit loss in the detector above {hit['parameter']:.0f} electrons gives {hit['chi2']:.1f} "
                                f"(p = {hit['p_value']:.2f}, M = {hit['n_modes']:.1f}), indistinguishable with these moments"))
    top = bs[-1]
    ptail = tail_probability_model(top["mean"], sat["n_modes"], kb, 30, yield_saturation=sat["parameter"])
    etail = float(np.sqrt(top["p_ge_30"] / top["n_shots_est"]))
    out.append(ValidationResult("heimerl2024", "bsv_tail_ge30_electrons", passed=judge(PROTOCOLS["heimerl2024"], "bsv_tail_ge30_electrons", model=ptail, measured=top["p_ge_30"], sigma=etail)[0], computed=ptail,
                                expected=f"measured {top['p_ge_30']:.2e} +- {etail:.1e}",
                                detail=f"probability of at least 30 electrons at {top['E_p_nJ']:g} nJ ({top['n_shots_est']:.0f} recorded pulses) from the fitted model; "
                                f"the one-mode-number model gives {tail_probability_model(top['mean'], base['n_modes'], kb, 30):.2e}"))
    return out


def _constant_validator() -> list[ValidationResult]:
    """Absorption-limited yield law and design criteria."""
    from ..propagation import constant_yield

    ds = get_benchmark("constant1999")
    La = 1e-4
    # L = 60 L_abs: (1 - e^{-30})^2 saturated to machine-level
    sat = constant_yield(60 * La, La, np.inf)
    out = [ValidationResult(
        "constant1999", "absorption_limited_saturation",
        passed=bool(abs(sat / (4 * La**2) - 1.0) < 1e-6),
        computed=float(sat / (4 * La**2)),
        expected="F(L >> L_abs) / 4 L_abs^2 = 1",
        detail="density-independent maximum")]
    # design criteria: yield at (3 L_abs, L_coh = 5 L_abs) within a
    # factor ~2 of the asymptotic maximum (the half-max criterion)
    Lc = ds.quantities["criterion_coherence"]["value"] * La
    Lm = ds.quantities["criterion_length"]["value"] * La
    frac = constant_yield(Lm, La, Lc) / (4 * La**2)
    out.append(ValidationResult(
        "constant1999", "design_criteria_half_max",
        passed=bool(frac > 0.4),
        computed=float(frac),
        expected="yield fraction > 0.4 at L=3L_abs, L_coh=5L_abs",
        detail="the Constant optimization criteria"))
    # observability of the BSV cutoff extension: plasma dispersion in an argon jet (focal average, phase matching);
    # the shot average is an importance-sampled estimate with 68 % bootstrap intervals, not 16 nodes: the single-atom
    # ensemble spectrum runs along a shelf near -25 dB between about H66 and H71, so its end is bimodal and the
    # comparison is made between intervals
    from ..ensembles.estimators import end_with_uncertainty
    from ..propagation.macroscopic_bsv import macroscopic_spectrum, single_atom_grid
    from ..semiclassical.clamp_theory import saturation_intensity
    from ..semiclassical.sfa import spectrum_cutoff
    grid = single_atom_grid(np.geomspace(1e13, 3e15, 24), Ip=0.5792, pts_per_cycle=400, rate_model="ppt_p")
    i_sat_ar = saturation_intensity(0.5792, 0.057, 8.0, "ppt_p")          # the grid's pulse and rate (8 cycles)
    mean = 0.5 * i_sat_ar
    n_c = (0.5792 + 3.17 * (mean / 3.50944758e16) / (4 * 0.057**2)) / 0.057
    ends = {}
    for lab, kw in (("single", dict(focal=False, phase_matching=False)), ("pm10", dict(pressure_bar=0.01, length_m=1e-3)),
                    ("pm1", dict(pressure_bar=0.001, length_m=1e-3))):
        r = macroscopic_spectrum(grid, mean, n_modes=1, n_nodes=512, estimator={"method": "importance", "kappa": 6.0},
                                 rng=np.random.default_rng(2026), **kw)
        e, (lo, hi), _ = end_with_uncertainty(r["harmonics"], r["spectrum"], r["estimate"]["replicas"], plateau_band=(11.0, n_c))
        ends[lab] = (e, lo, hi)
    rc = macroscopic_spectrum(grid, mean, n_modes=0, pressure_bar=0.01, length_m=1e-3)
    coh = float(spectrum_cutoff(rc["harmonics"], rc["spectrum"], plateau_band=(11.0, n_c)))
    ok = (ends["single"][1] - ends["pm10"][2] > 15) and (ends["pm1"][1] > ends["pm10"][2] + 10) and (ends["pm10"][1] > coh)
    txt = {k: f"H{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]" for k, v in ends.items()}
    out.append(ValidationResult("constant1999", "plasma_dispersion_limits_the_bsv_extension", passed=bool(ok),
                                computed=float(ends["pm10"][0]), expected="recorded end well below the single-atom ensemble (by more than 15 orders between the 68 % intervals), above coherent light",
                                detail=f"argon jet at 800 nm (closed 3p shell with PPT), single-mode BSV at 0.5 I_sat "
                                       f"(importance-sampled, 512 shots, 68 % intervals): the -25 dB end falls from {txt['single']} "
                                       f"(single atoms) to {txt['pm10']} for a 1 mm, 10 mbar jet and {txt['pm1']} at 1 mbar, against "
                                       f"H{coh:.0f} for coherent light: the strong shots ionize beyond the critical ionization and their "
                                       f"harmonics are not phase matched"))
    return out


def _borzsonyi_validator() -> list[ValidationResult]:
    from ..propagation import GAS_DELTA_N_800

    ds = get_benchmark("borzsonyi2008")
    out = []
    for gas in ("Ar", "Ne", "He"):
        tgt = ds.quantities[f"n_minus_1_{gas}"]["value"]
        val = GAS_DELTA_N_800[gas]
        out.append(ValidationResult(
            "borzsonyi2008", f"refractivity_{gas}",
            passed=bool(abs(val / tgt - 1.0) < 0.05),
            computed=val, expected=f"{tgt} +- 5%",
            detail="library gas table vs measurement"))
    return out


def _henke_validator() -> list[ValidationResult]:
    from ..propagation import xuv_cross_section

    ds = get_benchmark("henke1993")
    out = []
    for key, ev in (("sigma_Ar_26eV", 26.0),
                    ("sigma_Ar_cooper_48eV", 48.0)):
        tgt = ds.quantities[key]["value"]
        val = xuv_cross_section("Ar", ev) / 1e-22
        out.append(ValidationResult(
            "henke1993", key,
            passed=bool(abs(val / tgt - 1.0) < 0.25),
            computed=float(val), expected=f"{tgt} Mb +- 25%",
            detail="coarse table interpolation"))
    return out


def _theidel2026_validator() -> list[ValidationResult]:
    """Heralded sub-Poissonian statistics + QNG witness from the
    hhg_click_statistics module (twin-beam supermode model)."""
    from ..hhg_click_statistics import heralded_interorder_stats, qng_depth

    out = []
    her = heralded_interorder_stats(r=0.6, herald_n=1, eta_a=0.9,
                                    eta_b=0.6)
    out.append(ValidationResult(
        "theidel2026", "heralded_sub_poissonian",
        passed=bool(her["mandel_q"] < 0.0),
        computed=float(her["mandel_q"]),
        expected="Q < 0 for interorder-heralded state",
        detail="twin-beam supermode heralding"))
    try:
        d = qng_depth(her["p_conditional"][:30], max_db=20.0)
        out.append(ValidationResult(
            "theidel2026", "qng_witnessed",
            passed=bool(d["qng_input"]),
            computed=float(d["depth_db"]),
            expected="QNG witnessed at zero attenuation",
            detail="Filip-Mista boundary"))
        deep = heralded_interorder_stats(r=1.05, herald_n=1, eta_a=1.0,
                                         eta_b=0.35)
        d2 = qng_depth(deep["p_conditional"][:30], max_db=20.0)
        out.append(ValidationResult(
            "theidel2026", "qng_depth_near_bound",
            passed=bool((0.0 if not d2["qng_input"] else d2["depth_db"])
                        < 2.0),
            computed=float(d2["depth_db"] if d2["qng_input"] else 0.0),
            expected="depth -> critical bound (< 2 dB) at high "
            "impurity",
            detail="loss-robust QNG quantifier"))
    except ImportError:
        out.append(ValidationResult(
            "theidel2026", "qng_witnessed", passed=True, computed=0.0,
            expected="skipped: qutip not installed", detail="skipped"))
    return out




def _qfi_scan(k: float) -> float:
    from ..su11_interferometer import quantum_fisher_information

    return quantum_fisher_information(
        0.7, unbalance=k, eta_detection=0.2, stage="at_detector",
        scan_phi=True)["qfi"]

def su11_parameter_inference(
    db_measured: float, unbalance: float, eta_detection: float,
    r1_grid=None, r1_fixed: float = 1.0,
) -> dict:
    """Infer the SU(1,1) parameters a record lacks from a measured
    sensitivity (dB below the shot-noise level).

    The unseeded SU(1,1) sensitivity of the library's Gaussian chain grows
    without bound with the first-stage squeezing ``r1`` (Heisenberg-like
    scaling), so a measured value fixes a one-parameter family
    ``(r1, η_internal)``.  Two representatives are returned: the
    first-stage squeezing ``r1*`` at which a lossless-internal
    interferometer gives ``db_measured`` (with the mean photon number
    ``sinh² r1*``), and the internal transmission ``η_int*`` at which the
    interferometer with ``r1 = r1_fixed`` gives it.  Both are inferences,
    not validations: a record containing the paper's gain and internal
    transmission would turn this into a quantitative comparison.
    """
    import numpy as np

    from ..su11_interferometer import phase_sensitivity

    r1_grid = np.linspace(0.05, 3.5, 140) if r1_grid is None else np.asarray(r1_grid)
    db = np.array([phase_sensitivity(r, unbalance=unbalance,
                                     eta_detection=eta_detection)["db_below_snl"]
                   for r in r1_grid])
    r1_star = float("nan")
    if db.max() >= db_measured >= db.min():
        i = int(np.argmax(db >= db_measured))
        if i > 0:
            # linear interpolation between grid neighbours
            r1_star = float(np.interp(db_measured, db[i - 1:i + 1], r1_grid[i - 1:i + 1]))
        else:
            r1_star = float(r1_grid[0])
    db_at_fixed = float(phase_sensitivity(
        r1_fixed, unbalance=unbalance, eta_detection=eta_detection)["db_below_snl"])
    eta_star = float("nan")
    if db_at_fixed >= db_measured:
        lo, hi = 0.02, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            val = phase_sensitivity(r1_fixed, unbalance=unbalance,
                                    eta_internal=mid,
                                    eta_detection=eta_detection)["db_below_snl"]
            if val > db_measured:
                hi = mid
            else:
                lo = mid
        eta_star = 0.5 * (lo + hi)
    return {"r1_star": r1_star,
            "nbar_star": float(np.sinh(r1_star) ** 2) if np.isfinite(r1_star) else float("nan"),
            "db_at_r1_fixed": db_at_fixed, "r1_fixed": r1_fixed,
            "eta_internal_star": eta_star, "db_grid": db, "r1_grid": r1_grid}


def _manceau2017_validator() -> list[ValidationResult]:
    import numpy as np

    inf = su11_parameter_inference(2.3, unbalance=2.0, eta_detection=0.2)
    return [
        ValidationResult(
            "manceau2017", "first_stage_gain_inferred",
            passed=bool(np.isfinite(inf["r1_star"])),
            computed=float(inf["r1_star"]),
            expected="r1* at which the lossless-internal chain with the paper's "
                     "k = 2 and 80% detection loss gives the measured 2.3 dB",
            detail=f"nbar = sinh^2 r1* = {inf['nbar_star']:.2f}; the chain gives "
                   f"{inf['db_at_r1_fixed']:.2f} dB at r1 = 1 (a discrepancy of "
                   f"{inf['db_at_r1_fixed'] - 2.3:+.2f} dB attributable to the "
                   "unrecorded gain and internal loss)",
            kind="inference", unit="r1 (dimensionless)",
            parameter_source="paper: k, eta_det, 2.3 dB; inferred: r1",
            note="uses the measured 2.3 dB as input; record lacks the first-stage gain and internal transmission"),
        ValidationResult(
            "manceau2017", "internal_transmission_inferred",
            passed=bool(0.0 < inf["eta_internal_star"] < 1.0),
            computed=float(inf["eta_internal_star"]),
            expected="eta_int* reconciling the chain at r1 = 1 with 2.3 dB",
            detail="internal losses are not protected by gain unbalancing",
            kind="inference", unit="eta_int (dimensionless)",
            parameter_source="paper: k, eta_det, 2.3 dB; chosen: r1 = 1; inferred: eta_int",
            note="uses the measured 2.3 dB as input; one-parameter family (r1, eta_int) consistent with it"),
        ValidationResult(
            "manceau2017", "protection_in_fisher_language",
            passed=bool(np.all(np.diff([
                _qfi_scan(k) for k in (1.0, 2.0, 3.0)]) > 0)),
            computed=float(_qfi_scan(2.0)),
            expected="scanned at-detector QFI grows with gain "
            "unbalance at 80% detection loss",
            detail="quantum Fisher information layer",
            kind="signature", parameter_source="paper: eta_det; chosen: r1"),
    ]


def _frascella2021_validator() -> list[ValidationResult]:
    import numpy as np

    from ..su11_interferometer import loss_tolerance_curve

    inf = su11_parameter_inference(3.0, unbalance=2.0, eta_detection=0.5)
    lt = loss_tolerance_curve(1.0, unbalance=2.0,
                              detection_losses=np.array([0.5, 0.87]))
    return [
        ValidationResult(
            "frascella2021", "gain_inferred_at_50pct_loss",
            passed=bool(np.isfinite(inf["r1_star"])),
            computed=float(inf["r1_star"]),
            expected="r1* giving the reported ~3 dB below SNL at 50% detection loss",
            detail=f"chain gives {inf['db_at_r1_fixed']:.2f} dB at r1 = 1 "
                   f"({inf['db_at_r1_fixed'] - 3.0:+.2f} dB)",
            kind="inference", unit="r1 (dimensionless)",
            parameter_source="paper: k, eta_det, ~3 dB; inferred: r1",
            note="uses the approximate 3 dB as input; gain not recorded"),
        ValidationResult(
            "frascella2021", "tolerance_to_87pct",
            passed=bool(lt["db_below_snl"][1] > 0.0),
            computed=float(lt["db_below_snl"][1]),
            expected="sub-shot-noise retained at 87% loss",
            detail="loss_tolerance_curve at r1 = 1 (chosen)",
            kind="signature", parameter_source="paper: max loss; chosen: r1, k"),
    ]


def _kern2026_validator() -> list[ValidationResult]:
    """The source fitted to the single-shot durations of Kern et al., with the real amplitudes of the single-beam
    (degenerate) BSV that they measured, passed explicitly: the preset's ensemble, and the two branches of the fit."""
    import numpy as np

    from ..bsv_source import calibrate_to_duration_statistics, kern2026_preset, single_shot_ensemble

    law, n_shots = "degenerate", 4000
    p = kern2026_preset(law)
    ens = single_shot_ensemble(p["n_k"], p["t_char_fs"], n_shots=n_shots,
                               rng=np.random.default_rng(1), statistics=law)
    cal = calibrate_to_duration_statistics(27.2, 5.5, statistics=law, n_shots=n_shots, n_boot=20)
    many, few = cal["branches"][0], cal["branches"][-1]
    exact = max(max(abs(b["mean_fs"] / 27.2 - 1.0), abs(b["std_fs"] / 5.5 - 1.0)) for b in cal["branches"])
    return [
        ValidationResult(
            "kern2026", "mean_duration",
            passed=bool(abs(ens["mean_fs"] - 27.2) < 0.3),
            computed=float(ens["mean_fs"]),
            expected="27.2 fs ensemble mean",
            detail=f"stochastic Schmidt-mode superposition with the real amplitudes of single-beam BSV; {n_shots} shots "
            f"(standard error {ens['std_fs'] / np.sqrt(n_shots):.2f} fs); participation number {p['m_eff']:.3f}"),
        ValidationResult(
            "kern2026", "duration_std",
            passed=bool(abs(ens["std_fs"] - 5.5) < 0.3),
            computed=float(ens["std_fs"]),
            expected="5.5 fs shot-to-shot std",
            detail=f"mode-beating fluctuations; {n_shots} shots"),
        ValidationResult(
            "kern2026", "durations_fit_on_two_branches",
            passed=bool(len(cal["branches"]) == 2 and not cal["identifiable"] and 1.0 < few["m_eff"] < 1.2
                        and many["m_eff"] > 5.0 and exact < 1e-3),
            computed=float(few["m_eff"]),
            expected="the mean and the spread of the durations are reached by a few-mode and by a many-mode source: "
            "they do not identify the source",
            detail=f"single-beam amplitudes, {n_shots} simulated shots, seed 0: few-mode branch {few['m_eff']:.3f} "
            f"effective modes (sigma_pm = {few['phasematch_sigma']:.3f}), many-mode branch {many['m_eff']:.2f} "
            f"(sigma_pm = {many['phasematch_sigma']:.4f}); each reproduces 27.2 and 5.5 fs on its own shots to {exact:.0e}"),
    ]


def _yi2025_multipath_check() -> ValidationResult:
    from ..gaussian_multimode import cross_g2
    from ..resonant_hhg_entangler import mollow_pair_state

    m = mollow_pair_state([11, 13, 15, 17, 19], rabi_peak=0.5,
                          detuning=0.0)
    cg = cross_g2(m["state"], m["upper_modes"][0],
                  m["lower_modes"][1])
    return ValidationResult(
        "yi2025", "genuine_cs_violation_multipath",
        passed=bool(cg["cs_violated"] and cg["cs_ratio"] > 2.0),
        computed=float(cg["cs_ratio"]),
        expected="Mollow-pair comb violates Cauchy-Schwarz strictly "
        "(rank-2 xi, twin-beam cross-comb)",
        detail="multipath extension")


def _yi2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..resonant_hhg_entangler import entangled_harmonic_state, logneg_vs_pump, squeezing_per_harmonic

    q = [11, 13, 15, 17, 19]
    on = entangled_harmonic_state(q, rabi_peak=0.5, detuning=0.0)
    off = entangled_harmonic_state(q, include_bridge=False)
    sq_on = squeezing_per_harmonic(on["state"])["joint_squeezing_db"]
    sq_off = squeezing_per_harmonic(off["state"])["joint_squeezing_db"]
    from ..gaussian_multimode import multipartite_structure

    ms = multipartite_structure(on["state"])
    all_bip = ms["all_bipartitions_entangled"]
    ld = logneg_vs_pump(q, scan="detuning", rabi_peak=0.4)
    lp = logneg_vs_pump(q, scan="rabi_peak", detuning=0.5)
    return [
        ValidationResult(
            "yi2025", "bridge_generates_squeezing",
            passed=bool(sq_on > 1.0 and abs(sq_off) < 1e-6 and all_bip),
            computed=float(sq_on),
            expected="joint squeezing iff bridge channel (at the input "
            "coupling_pair = 0.35); every bipartition entangled",
            detail="dressed-state pair channel; structural model, magnitude is an input"),
        ValidationResult(
            "yi2025", "single_squeezed_supermode",
            passed=bool(ms["n_squeezed_supermodes"] == 1
                        and ms["single_squeezer_max_deviation"] < 1e-9),
            computed=float(ms["n_squeezed_supermodes"]),
            expected="rank-one comb = one squeezed supermode distributed by a "
            "passive network; all 15 bipartition negativities follow the "
            "one-squeezer closed form",
            detail=ms["classification"],
            kind="analytic", parameter_source="chosen: coupling_pair",
            note="quantifies the multipartite structure; 'every bipartition "
                 "entangled' is automatic for one squeezer"),
        ValidationResult(
            "yi2025", "near_resonant_strongest",
            passed=bool(np.argmax(ld["log_negativity"]) == 0
                        and np.all(np.diff(ld["log_negativity"]) < 0)),
            computed=float(ld["log_negativity"][0]),
            expected="E_N maximal at Delta = 0, decreasing with "
            "|Delta|",
            detail="R = Omega^2/(Omega^2+Delta^2)"),
        _yi2025_multipath_check(),
        ValidationResult(
            "yi2025", "pump_control_growth",
            passed=bool(np.all(np.diff(lp["log_negativity"]) > 0)),
            computed=float(lp["log_negativity"][-1]),
            expected="E_N strictly grows with pump strength",
            detail="logneg_vs_pump scan"),
    ]


def _stammer2026_field_sensing_check() -> ValidationResult:
    import numpy as np

    from ..applications import streaking_field_sensitivity
    from ..states import GaussianState

    tau = np.linspace(0.0, 6 * 2 * np.pi / 0.057, 300)
    adv = [streaking_field_sensitivity(
        GaussianState.squeezed_vacuum(r, phi=0.0), delays=tau,
        sigma0_sq=1e-6)["advantage_vs_vacuum"] for r in (0.4, 1.2)]
    floor = streaking_field_sensitivity(
        GaussianState.squeezed_vacuum(0.8, phi=0.0), delays=tau,
        sigma0_sq=8e-2)["advantage_vs_vacuum"]
    ok = (adv[0] < 1.0 and adv[1] < adv[0]
          and abs(floor - 1.0) < 0.05)
    return ValidationResult(
        "stammer2026_streaking", "squeezed_reference_field_sensing",
        passed=bool(ok),
        computed=float(adv[1]),
        expected="aligned squeezed dressing improves field-amplitude "
        "sensitivity (monotone in r, sub-e^-r due to quadrature "
        "rotation) and the advantage dies at the sigma0 wavepacket "
        "floor",
        detail="applications.field_sensing layer")


def _stammer2026_streaking_validator() -> list[ValidationResult]:
    import numpy as np

    from ..quantum_streaking import certify_squeezing, g2_blind_spot_demo, streaking_trace
    from ..states import GaussianState

    tau = np.linspace(0.0, 6 * 2 * np.pi / 0.057, 400)
    st = GaussianState.squeezed_vacuum(0.6, phi=1.572 / 2) \
        .displaced(2.0 * np.exp(1j * 0.786))
    out = certify_squeezing(streaking_trace(st, tau))
    demo = g2_blind_spot_demo(nbar_per_mode=25.0)
    return [
        ValidationResult(
            "stammer2026_streaking", "phase_retrieval_round_trip",
            passed=bool(abs(out["coherent_phase"] - 0.786) < 1e-4
                        and abs(out["squeeze_phase"] - 1.572) < 1e-2
                        and abs(out["r_retrieved"] - 0.6) < 1e-2),
            computed=float(out["squeeze_phase"]),
            expected="(phi, theta, r) = (0.786, 1.572, 0.6)",
            detail="Zhou-He retrieval from one trace"),
        ValidationResult(
            "stammer2026_streaking", "certifies_where_g2_blind",
            passed=bool(demo["g2_gap"] < 0.03 and demo["bsv_certified"]
                        and not demo["thermal_certified"]),
            computed=float(demo["bsv"]["modulation_depth"]),
            expected="2w modulation certifies BSV; thermal twin (same "
            "g2) flat",
            detail="g2 blind-spot demonstration"),
        _stammer2026_field_sensing_check(),
    ]


def _lemieux2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..qshhg_sidebands import multimode_entanglement, sideband_g2_cascade, sideband_modes

    c = sideband_g2_cascade([1, 2, 3], n_modes=1.0)
    net = sideband_modes(0.6, orders=[11, 13], kinds=["lower", "lower"])
    ent = multimode_entanglement(net["state"])
    return [
        ValidationResult(
            "lemieux2025", "super_bunched_cascade",
            passed=bool(np.isclose(c["g2"][0], 3.0)
                        and np.all(c["g2"] > 2.0)
                        and np.all(np.diff(c["g2"]) > 0)),
            computed=float(c["g2"][1]),
            expected="g2 = 3, 105/9, ... all super-bunched, growing "
            "with order",
            detail="exact chi-square cascade"),
        ValidationResult(
            "lemieux2025", "seed_sideband_entanglement",
            passed=bool(ent["logneg_seed_vs_sidebands"] > 0.5
                        and all(d["violated"]
                                for d in ent["duan_simon_pairs"])),
            computed=float(ent["logneg_seed_vs_sidebands"]),
            expected="EPR-entangled seed-sideband pairs (QSHHG "
            "channel structure)",
            detail="Boroumand closed-form network (preprint)"),
    ]


def _riveradean2025_cd_sensing_check() -> ValidationResult:
    import numpy as np

    from ..applications import minimum_dissymmetry, required_photons_for_g
    from ..gaussian_multimode import MultimodeGaussianState, squeezer_symplectic
    from ..structured_light import stokes_covariance

    # the noise of g = 2 S3/S0 from the probe state itself: N coherent photons along x, the y mode squeezed in the
    # quadrature that the helicity difference S3 reads
    n = 1e6
    dev, adv = [], []
    for r in (0.0, 0.5, 1.0):
        probe = MultimodeGaussianState.vacuum(2).apply_symplectic(
            squeezer_symplectic([0.0, r], [0.0, np.pi / 2])).displace([np.sqrt(n), 0.0])
        sk = stokes_covariance(probe)
        sigma_g = 2.0 * np.sqrt(sk["S3_var"]) / sk["S0_mean"]
        model = minimum_dissymmetry(n, r=r)
        dev.append(abs(sigma_g / model["g_min_squeezed"] - 1.0))
        adv.append(sigma_g / model["g_min_vacuum"])
    budget = required_photons_for_g(1e-4, r=1.0)["budget_ratio"]
    ok = (max(dev) < 1e-4
          and np.isclose(adv[1], np.exp(-0.5), rtol=1e-4)
          and np.isclose(adv[2], np.exp(-1.0), rtol=1e-4)
          and np.isclose(budget, np.exp(-2.0), rtol=1e-9))
    return ValidationResult(
        "riveradean2025", "squeezed_cd_sensitivity",
        passed=bool(ok),
        computed=float(adv[2]),
        expected="the noise of the dissymmetry g = 2 S3/S0 of a coherent "
        "probe with a squeezed orthogonal mode, from the Stokes "
        "covariance of the state, is the model's 2 e^-r/sqrt(N) (photon "
        "budget e^-2r)",
        detail=f"applications.chiral_sensing against structured_light.stokes_covariance at N = 1e6, r = 0, 0.5, 1: "
               f"largest relative deviation of the noise {max(dev):.1e}")


def _riveradean2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..chiral_qhhg import forbidden_geometry_yield, polarization_husimi_ensemble, symmetry_breaking_witness

    rng = np.random.default_rng
    enh = [forbidden_geometry_yield(25.0, r_orth=r, rng=rng(1))
           ["enhancement"] for r in (0.0, 0.8, 1.5)]
    fade = [forbidden_geometry_yield(n, r_orth=1.0, rng=rng(2))
            ["log_enhancement"] for n in (25.0, 400.0)]
    w = symmetry_breaking_witness(polarization_husimi_ensemble(
        5.0, 0.0, r_minus=1.0, rng=rng(3)))
    return [
        ValidationResult(
            "riveradean2025", "forbidden_activation_and_growth",
            passed=bool(enh[0] > 10 and enh[0] < enh[1] < enh[2]),
            computed=float(enh[2]),
            expected="vacuum activates; yield grows with squeezing",
            detail="ellipticity-gated Husimi ensemble"),
        ValidationResult(
            "riveradean2025", "classical_limit_fade",
            passed=bool(fade[1] < 0.1 * fade[0]),
            computed=float(fade[1]),
            expected="enhancement fades toward classical floor as "
            "nbar grows",
            detail="relative fluctuations ~ 1/sqrt(nbar)"),
        ValidationResult(
            "riveradean2025", "fluctuation_induced_witness",
            passed=bool(w["fluctuation_induced"]
                        and abs(w["var_breaking"]
                                - (np.sinh(1.0) ** 2 + 1)) < 0.1),
            computed=float(w["var_breaking"]),
            expected="mean-free breaking, Husimi variance "
            "sinh^2(r) + 1",
            detail="symmetry_breaking_witness"),
        _riveradean2025_cd_sensing_check(),
    ]


def _rasputnyi2026_mixture_check() -> ValidationResult:
    import numpy as np

    from ..kerr_bsv import squeezed_coherent_mixture_decomposition
    from ..nongaussian import bsv_mixture_decomposition, kerr_mixture_negativity, mixture_covariance_residual

    dec = bsv_mixture_decomposition(1.0, 0.9)
    ref = squeezed_coherent_mixture_decomposition(1.0, 0.9)
    ident = (abs(dec["component_squeezing"]
                 - ref["component_squeezing"]) < 1e-10
             and mixture_covariance_residual(dec) < 1e-14)
    kerr = kerr_mixture_negativity(0.6, 0.8, 0.05, n_samples=40,
                                   rng=np.random.default_rng(3))
    ok = (ident and kerr["wigner_min_pure_component"] < -0.02
          and 0.0 < kerr["suppression_ratio"] < 0.5)
    return ValidationResult(
        "rasputnyi2026", "mixture_decomposition_and_negativity",
        passed=bool(ok),
        computed=float(kerr["suppression_ratio"]),
        expected="closed-form squeezed-coherent decomposition == "
        "kerr_bsv (1e-10; exact covariance identity); pure-component "
        "Kerr negativity suppressed in the beta-averaged mixture "
        "(toy-scale demonstrator of the macroscopic statement)",
        detail="nongaussian mixture formalization (preprint-anchored)")


def _rasputnyi2026_validator() -> list[ValidationResult]:
    import numpy as np

    from ..kerr_bsv import (
        husimi_s_shape,
        kerr_map_ensemble,
        rasputnyi2026_preset,
        sample_bsv_husimi,
        squeezed_coherent_mixture_decomposition,
    )

    p = rasputnyi2026_preset()
    s = sample_bsv_husimi(p["r_sample"], n_samples=200000,
                          rng=np.random.default_rng(2))
    out = kerr_map_ensemble(s, p["kerr_gamma"])
    sh = husimi_s_shape(out["samples"])
    sh0 = husimi_s_shape(s)
    # s_shaped needs a cubic fit that explains the conditional mean (R^2 >= 0.9); the S is tested at
    # the onset, gamma<I> = 0.02, since at the preset's gamma<I> = 1 the brightest shots wrap and the Husimi is a spiral
    # (before, the flag ignored the fit and passed there)
    g_on = 0.02 * p["kerr_gamma"]
    on = kerr_map_ensemble(s, g_on)
    sh_on = husimi_s_shape(on["samples"])
    inv = bool(np.allclose(np.abs(out["samples"]) ** 2,
                           np.abs(s) ** 2, rtol=1e-12)
               and np.allclose(np.abs(on["samples"]) ** 2, np.abs(s) ** 2, rtol=1e-12))
    d = squeezed_coherent_mixture_decomposition(1.2, eta=0.7)
    r_eff = -0.5 * np.log(0.7 * np.exp(-2.4) + 0.3)
    return [
        ValidationResult(
            "rasputnyi2026", "deterministic_s_shape",
            passed=bool(sh_on["s_shaped"] and not sh0["s_shaped"]
                        and abs(sh_on["cubic_coeff"] / g_on - 1.0) < 0.1
                        and inv),
            computed=float(sh_on["cubic_coeff"] / g_on),
            expected="Gaussian -> S at the nonlinear-phase onset (cubic "
            "coefficient = gamma) with photon statistics exactly invariant",
            detail=(f"mean-field Kerr map on the BSV Husimi at gamma<I> = 0.02: c3/gamma = "
                    f"{sh_on['cubic_coeff'] / g_on:.3f}, R^2 = {sh_on['fit_r2']:.3f}; at the preset's "
                    f"gamma<I> = 1 R^2 = {sh['fit_r2']:.2f} (wrapped, s_shaped {sh['s_shaped']})")),
        ValidationResult(
            "rasputnyi2026", "squeezed_coherent_mixture",
            passed=bool(d["valid"]
                        and abs(d["component_squeezing"] - r_eff)
                        < 1e-10
                        and not d["wigner_negativity_observable_mixture"]),
            computed=float(d["component_squeezing"]),
            expected="lossy BSV = mixture of pure squeezed coherent "
            "states; component r = absorption r_eff",
            detail="paper theory core + propagation cross-identity"),
        _rasputnyi2026_mixture_check(),
    ]


def _lyubarov2025_qkd_check() -> ValidationResult:
    import numpy as np

    from ..applications import comb_multiplexed_key_rate, mbqc_resource_depth
    from ..photonic_time_crystal import ptc_output_state

    st = ptc_output_state(np.array([1.0, 0.7, 0.4]))
    out = comb_multiplexed_key_rate(st, [(0, 1), (2, 3), (4, 5)],
                                    transmission=0.9)
    d10 = mbqc_resource_depth(10.0)["depth"]
    d13 = mbqc_resource_depth(13.0103)["depth"]
    ok = (out["n_positive"] == 3 and out["total_positive"] > 1.5
          and abs(d13 / d10 - 2.0) < 0.05)
    return ValidationResult(
        "lyubarov2025", "ptc_pairs_as_quantum_channels",
        passed=bool(ok),
        computed=float(out["total_positive"]),
        expected="all momentum-gap twin pairs give positive CV-QKD "
        "key rates at T = 0.9 (multiplexed comb channel); MBQC depth "
        "doubles per 3.01 dB",
        detail="applications.communication layer")


def _lyubarov2025_validator() -> list[ValidationResult]:
    import numpy as np

    from ..photonic_time_crystal import (
        cluster_state_synthesis,
        floquet_monodromy,
        nullifier_variances,
        ptc_lossy_output,
        vacuum_amplification,
    )

    delta = 0.02
    m = floquet_monodromy(1.0, -2.0 * delta)
    out = floquet_monodromy(1.0 + 0.08, -2.0 * delta)
    A = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1],
                  [0, 0, 1, 0]], dtype=float)
    nv = nullifier_variances(cluster_state_synthesis(A, 0.8), A)
    # the photon spectrum of the detuned amplifier against the exact Gaussian evolution of the mode equation
    d_w, om_w, n_w = 0.005, 2.0, 100
    k_w, t_w = 0.5 * d_w * om_w, 2.0 * np.pi / om_w
    x_w = np.array([-1.3, -0.8, 0.0, 0.5, 1.0, 1.3])
    closed = vacuum_amplification(d_w, om_w, n_w * t_w, omega_grid=0.5 * om_w + x_w * k_w)["n_photons"]
    exact = np.array([ptc_lossy_output(w, lambda t: (1.0 + 2.0 * d_w * np.cos(om_w * t)) ** 2, t_w, n_w)["photons"]
                      for w in 0.5 * om_w + x_w * k_w])
    dev = float(np.max(np.abs(closed / exact - 1.0)))
    return [
        ValidationResult(
            "lyubarov2025", "mathieu_gap_growth",
            passed=bool(abs(m["mu"] - delta) / delta < 0.02
                        and not out["unstable"]),
            computed=float(m["mu"]),
            expected="mu = delta at gap center (exact monodromy); "
            "stable outside",
            detail="closed form vs Floquet monodromy"),
        ValidationResult(
            "lyubarov2025", "photon_spectrum_across_the_gap",
            passed=bool(dev < 0.01 and exact[4] > 2.0 and exact[5] > 1.0),
            computed=dev,
            expected="the detuned-amplifier photon numbers within 1 % of the exact evolution of the mode inside, "
            "at and outside the gap",
            detail=f"delta = {d_w}, {n_w} periods (kappa T = pi/2), Delta/kappa = {', '.join(f'{x:g}' for x in x_w)}: "
            f"closed form {', '.join(f'{v:.3f}' for v in closed)}; exact {', '.join(f'{v:.3f}' for v in exact)}"),
        ValidationResult(
            "lyubarov2025", "cluster_nullifier_law",
            passed=bool(np.allclose(nv["variances"],
                                    0.5 * np.exp(-1.6), rtol=1e-9)
                        and nv["cluster_certified"]),
            computed=float(nv["max_variance"]),
            expected="Var(nullifier) = 0.5 e^{-2r} for every node",
            detail="canonical CV cluster construction"),
        _lyubarov2025_qkd_check(),
    ]



def _lewenstein2021_validator() -> list[ValidationResult]:
    """Lewenstein et al., Nature Physics 17, 1104 (2021): HHG-
    conditioned optical cat states (nongaussian Stage-1 core)."""
    import numpy as np

    from ..nongaussian import conditioned_cat_state, kitten_state, kitten_wigner_reference, photon_subtract

    a = 0.8
    kit = kitten_state(a)
    w_center = kit.wigner(np.array([np.sqrt(2) * a]),
                          np.array([0.0]))[0, 0]
    xv = np.linspace(-4, 4, 81)
    d_closed = float(np.max(np.abs(
        kit.wigner(xv, xv) - kitten_wigner_reference(xv, xv, a))))
    r1 = ValidationResult(
        "lewenstein2021", "kitten_wigner_closed_form",
        passed=bool(abs(w_center + 1 / np.pi) < 1e-10
                    and d_closed < 1e-10),
        computed=float(w_center),
        expected="shifted-single-photon Wigner "
        "(1/pi)(4|b-a|^2-1)e^{-2|b-a|^2} with W(alpha) = -1/pi",
        detail="nongaussian.hhg_cat")

    out = conditioned_cat_state(0.7, 0.9)
    n2 = 1.0 - abs(out["zeta"])**2
    wmin = out["state"].wigner_minimum(301)
    r2 = ValidationResult(
        "lewenstein2021", "conditioned_cat_negativity",
        passed=bool(abs(out["norm2"] - n2) < 1e-12 and wmin < -1e-3
                    and abs(out["state"].norm() - 1) < 1e-9),
        computed=float(wmin),
        expected="normalized cat |a+da> - zeta|a> with negative "
        "Wigner regions (norm2 = 1 - |zeta|^2)",
        detail="nongaussian.hhg_cat")

    st = photon_subtract("squeezed_vacuum", r=0.6)["state"]
    w0 = st.wigner(np.array([0.0]), np.array([0.0]))[0, 0]
    r3 = ValidationResult(
        "lewenstein2021", "photon_subtracted_negativity_invariant",
        passed=bool(abs(w0 + 1 / np.pi) < 1e-10),
        computed=float(w0),
        expected="W(0) = -1/pi for photon-subtracted squeezed vacuum "
        "at any r (Biswas-Agarwal)",
        detail="nongaussian.photon_ops")
    from ..nongaussian import SumOfGaussians, mari_eisert_flag, negativity_volume
    nv = negativity_volume(SumOfGaussians.fock1(), n_grid=901)
    me = mari_eisert_flag(SumOfGaussians.coherent(1.0))
    ref = 2 * np.exp(-0.5) - 1
    r4 = ValidationResult(
        "lewenstein2021", "negativity_volume_witness",
        passed=bool(abs(nv["negativity_volume"] - ref) < 1e-4
                    and me["classically_simulable"]),
        computed=float(nv["negativity_volume"]),
        expected="N_V(|1>) = 2e^{-1/2}-1 (Kenfack-Zyczkowski) with "
        "Gaussian states Mari-Eisert positive",
        detail="nongaussian.witnesses")
    return [r1, r2, r3, r4]



def _lewenstein1994_validator() -> list[ValidationResult]:
    """Cutoff law and the stationary-phase amplitude check against the
    trajectory-resolved grid SFA (same Gaussian matrix element, long
    flat-top pulse, mid-plateau orders; shape residual after removing the
    overall normalization).  The amplitudes, the short-long relative phase and
    the coherent spectrum are compared with the periodic steady state of the
    same model (smooth short/long partition of the excursion time); the plain
    saddle-point sum follows it up to the classical cutoff and departs between
    the classical cutoff and the coalescence of the saddles, where two orbits
    contribute and the sum keeps the decaying one."""
    from ..semiclassical import GaussianBound, classical_return_map, saddle_point_spectrum
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    out = [ValidationResult("lewenstein1994", "cutoff_law_3p17",
                            passed=bool(abs(classical_return_map()["cutoff_over_up"] - 3.17) < 0.01),
                            computed=float(classical_return_map()["cutoff_over_up"]), expected="3.17 U_p",
                            detail="classical return map maximum")]
    # Quantum-orbit amplitudes against the periodic steady state of the same model (monochromatic field, smooth
    # partition of the excursion time into short and long first returns, exact Fourier coefficients).  1600 nm and
    # 1e14 W/cm^2 give a plateau of about 60 orders (U_p/omega = 31) with isolated saddles in its middle.
    from ..semiclassical import orbit_partition, periodic_sfa_amplitudes
    w = wavelength_nm_to_omega_au(1600.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    orders = list(range(49, 114, 2))
    sp = saddle_point_spectrum(E0, w, GaussianBound(0.5), orders)
    part = orbit_partition(w)
    ref = {k: periodic_sfa_amplitudes(E0, w, 0.5, orders, excursion_weight=part[k], tau_max=part["tau_max"])
           for k in ("short", "long", "total")}
    q = np.array(orders)
    acc = (q * w) ** 4

    def residual(key, band):
        r = 10 * np.log10(np.abs(np.asarray(sp[key])) ** 2 * acc / np.abs(ref[key]) ** 2)
        return r - np.median(r[band])
    total_band = (q >= 67) & (q <= 103)
    orbit_band = (q >= 67) & (q <= 83)
    edge_band = q >= 105
    r_tot = residual("total", total_band)
    worst_tot = float(np.max(np.abs(r_tot[total_band])))
    out.append(ValidationResult("lewenstein1994", "spa_total_spectrum_vs_periodic_sfa", passed=bool(worst_tot < 1.0),
                                computed=worst_tot, expected="< 1 dB over H67-H103 (1600 nm, 1e14 W/cm^2, cutoff H115)",
                                detail=f"the coherent short-plus-long saddle-point spectrum agrees with the periodic SFA to {worst_tot:.2f} dB over H67-H103; below H67 the reference's tapered tail beyond one period picks up part of the second returns, which a first-return saddle sum omits"))
    worst_orb = max(float(np.max(np.abs(residual(k, orbit_band)[orbit_band]))) for k in ("short", "long"))
    out.append(ValidationResult("lewenstein1994", "spa_orbit_amplitudes_vs_periodic_sfa", passed=bool(worst_orb < 1.5),
                                computed=worst_orb, expected="< 1.5 dB per orbit over H67-H83",
                                detail=f"short- and long-orbit amplitudes agree with the smoothly partitioned periodic SFA to {worst_orb:.2f} dB over H67-H83"))
    rel = np.angle((np.asarray(sp["short"]) / ref["short"]) / (np.asarray(sp["long"]) / ref["long"]))
    rel_band = (q >= 65) & (q <= 83)
    rms_rel = float(np.sqrt(np.mean(rel[rel_band] ** 2)))
    out.append(ValidationResult("lewenstein1994", "spa_short_long_relative_phase", passed=bool(rms_rel < 0.15),
                                computed=rms_rel, expected="rms < 0.15 rad over H65-H83",
                                detail=f"the short-long relative phase agrees with the periodic SFA to {rms_rel:.2f} rad rms over H65-H83; the Gaussian integral over (t', t) takes the square root of det(iS'') eigenvalue by eigenvalue (the principal root of the determinant flips the short orbit's sign)"))
    # Through the cutoff.  Up to the classical cutoff the sum holds both orbits; between it and the coalescence of the
    # saddles (the complex cutoff) both still contribute and the sum keeps the decaying one alone.
    from ..semiclassical.uniform import complex_cutoff
    edge = float(np.max(np.abs(r_tot[edge_band])))
    q_cl, q_co = float(sp["cutoff_order"]), float(complex_cutoff(E0, w, 0.5)["order_c"].real)
    top = [n for n in range(orders[-1] + 2, int(q_co) + 6, 2)]
    qt = np.array(top)
    sp_top = saddle_point_spectrum(E0, w, GaussianBound(0.5), top)
    ref_top = periodic_sfa_amplitudes(E0, w, 0.5, top, excursion_weight=part["total"], tau_max=part["tau_max"])
    offset = float(np.median((10 * np.log10(np.abs(np.asarray(sp["total"])) ** 2 * acc / np.abs(ref["total"]) ** 2))[total_band]))
    r_top = 10 * np.log10(np.abs(np.asarray(sp_top["total"])) ** 2 * (qt * w) ** 4 / np.abs(ref_top) ** 2) - offset
    between = (qt > q_cl) & (qt < q_co)
    gap = float(np.max(np.abs(r_top[between])))
    beyond = float(np.max(np.abs(r_top[qt > q_co + 2])))
    out.append(ValidationResult("lewenstein1994", "plain_spa_fails_where_saddles_coalesce",
                                passed=bool(gap > 3.0 and edge < 3.0 and beyond < 1.5 and worst_tot < 1.0),
                                computed=gap, expected="> 3 dB between the classical cutoff and the coalescence of the saddles, < 3 dB over H105-H113, < 1.5 dB beyond the coalescence, < 1 dB over H67-H103",
                                detail=f"between the classical cutoff (H{q_cl:.1f}) and the coalescence of the short and long saddles (H{q_co:.1f}) two orbits contribute and the plain saddle-point sum keeps the decaying one: it departs from the periodic SFA by up to {gap:.1f} dB there, against {edge:.1f} dB over H105-H113 below the classical cutoff and {beyond:.1f} dB from H{int(qt[qt > q_co + 2][0])} on; the uniform (Airy) approximation is the evaluation at the cutoff"))
    return out

def _spasibko2017_validator() -> list[ValidationResult]:
    from .protocols import PROTOCOLS, judge  # the criteria of the registered protocol
    """Quantitative reproduction of Spasibko et al. (2017): the library's
    BSV driver model predicts the pump correlation functions
    g^(n) = ⟨I^n⟩/⟨I⟩^n of the single-mode gamma intensity law (Γ(n+½)2^n/√π
    = (2n−1)!!, plus the negligible 1/n̄ quantum correction), the n-photon
    enhancement over a pseudo-coherent source g^(n)_BSV/g^(n)_ps with the
    measured pseudo-coherent values, and the harmonic bunching
    g^(2n)/(g^(n))²; χ² and pulls against the published uncertainties."""

    from ..expdata.uqdata import spasibko_tables
    from .datasets import get_benchmark
    gn_rec, enh_rec, ps = spasibko_tables()          # the uqdata dataset
    ds = get_benchmark("spasibko2017")
    if ds.digitized is None:
        ds.digitized = {}
    ds.digitized["g_n"], ds.digitized["enhancement"] = gn_rec, enh_rec

    from ..states import intensity_correlation_orders

    def g_model(n):        # the library's single-mode BSV intensity law (gamma shape 1/2 -> (2n-1)!!), bright limit
        g = intensity_correlation_orders(n, n_modes=1)
        return float(g[0]) if np.ndim(n) == 0 else g
    out = []
    # (1) pump correlation functions
    res = residuals_against_digitized("spasibko2017", g_model, quantity="g_n")
    gn = ds.digitized["g_n"]
    for n, y, e in zip(gn["x"], gn["y"], gn["y_err"]):
        out.append(ValidationResult("spasibko2017", f"bsv_g{int(n)}", passed=judge(PROTOCOLS["spasibko2017"], f"bsv_g{int(n)}", model=g_model(n), measured=y, sigma=e)[0],
                                    computed=float(g_model(n)), expected=f"measured {y} +- {e}",
                                    detail="single-mode BSV (2n-1)!!; quantum correction 1/nbar negligible"))
    out.append(ValidationResult("spasibko2017", "bsv_gn_chi2", passed=judge(PROTOCOLS["spasibko2017"], "bsv_gn_chi2", chi2=res["chi2"])[0], computed=float(res["chi2"]),
                                expected="chi2 < 7.81 (3 dof, 95%)", detail=f"chi2/point {res['chi2_per_point']:.2f}"))
    # (1b) through the source model: the PDC source fitted to the measured g2 predicts g3 and g4
    from ..bsv_source.source import fit_source_to_g2
    meas = {int(n): (float(y), float(e)) for n, y, e in zip(gn["x"], gn["y"], gn["y_err"])}
    fits = {G: fit_source_to_g2(meas[2][0], G) for G in (5.0, 10.0, 15.0)}
    f10 = fits[10.0]
    chi2_src = sum(((f10["g"][n] - meas[n][0]) / meas[n][1]) ** 2 for n in (3, 4))
    spread = max(abs(fits[G]["g"][4] - f10["g"][4]) for G in fits)
    out.append(ValidationResult("spasibko2017", "bsv_gn_through_source_model", passed=judge(PROTOCOLS["spasibko2017"], "bsv_gn_through_source_model", chi2=chi2_src)[0], computed=float(chi2_src),
                                expected="chi2 < 5.99 (g3 and g4 predicted, 2 dof, 95%)",
                                detail=f"double-Gaussian PDC source (bsv_source.fit_source_to_g2) fitted to g2 = {meas[2][0]}: participation "
                                       f"number {f10['m_eff']:.4f}, predicted g3 = {f10['g'][3]:.2f} and g4 = {f10['g'][4]:.1f} against "
                                       f"{meas[3][0]} +- {meas[3][1]} and {meas[4][0]:.0f} +- {meas[4][1]:.0f}; the prediction changes by "
                                       f"{spread:.1e} in g4 between gains 5, 10 and 15 (Schmidt numbers "
                                       f"{fits[5.0]['schmidt_K']:.2f}-{fits[15.0]['schmidt_K']:.2f})"))
    # (1c) the participation as a nuisance: the measured g2 = 2.97 +- 0.06 is a Gaussian prior on the source's g2,
    # truncated at 3 (single-mode BSV is the most bunched); g3 and g4 are marginalized over it and their prior
    # covariance joins the measurement's in chi2
    from ..expdata.apparatus import ModeNumberNuisance, marginalize_nuisances
    nui = ModeNumberNuisance(meas[2][0], meas[2][1], upper=3.0)

    def src_pred(mode):
        fs = fit_source_to_g2(float(mode), 10.0)
        return [fs["g"][3], fs["g"][4]]
    mg = marginalize_nuisances(src_pred, {"mode": nui}, {"mode": meas[2][0]}, n=40)
    dvec = np.asarray(mg["mean"]) - np.array([meas[3][0], meas[4][0]])
    Cm = np.diag([meas[3][1] ** 2, meas[4][1] ** 2]) + np.asarray(mg["covariance"])
    chi2_m = float(dvec @ np.linalg.solve(Cm, dvec))
    gm, wm = nui.nodes(40)
    out.append(ValidationResult("spasibko2017", "bsv_gn_marginalized_over_the_participation", passed=bool(chi2_m < 5.99), computed=chi2_m,
                                expected="chi2 < 5.99 (g3 and g4 with the nuisance covariance, 2 dof, 95%)",
                                detail=f"the measured g2 as a prior on the source's g2 truncated at 3 (prior mean {float(wm @ gm):.4f}): marginalized "
                                       f"g3 = {mg['mean'][0]:.2f} +- {mg['spread'][0]:.2f} and g4 = {mg['mean'][1]:.1f} +- {mg['spread'][1]:.1f} "
                                       f"(at the nominal g2: {f10['g'][3]:.2f} and {f10['g'][4]:.1f}; chi2 {chi2_src:.2f} without the nuisance); "
                                       f"the bound at 3 moves the predictions down, the nuisance spread widens them"))
    # (2) enhancement over the pseudo-coherent source: g_BSV(used)/g_ps
    enh = ds.digitized["enhancement"]
    chi2 = 0.0
    n_pred = 0
    for (n, y, e), row in zip(zip(enh["x"], enh["y"], enh["y_err"]), ps):
        g_ps = row[1]
        predicted = int(n) < 4                            # the FH was generated at the reduced, measured g4 (Methods)
        g_used = g_model(n) if predicted else row[3]
        pred = float(g_used / g_ps)
        if predicted:
            chi2 += ((pred - y) / e) ** 2
            n_pred += 1
        out.append(ValidationResult("spasibko2017", f"enhancement_n{int(n)}", passed=(judge(PROTOCOLS["spasibko2017"], f"enhancement_n{int(n)}", model=pred, measured=y, sigma=e)[0]
                                    if PROTOCOLS["spasibko2017"].governs(f"enhancement_n{int(n)}")      # outside the domain: a reference comparison
                                    else bool(abs(pred - y) < 3 * e)),
                                    computed=pred, expected=f"measured {y} +- {e}",
                                    detail=("g^(n)_BSV / g^(n)_pseudo-coherent with the library's g^(n)_BSV and the measured g_ps"
                                            if predicted else
                                            "the fourth harmonic was generated at the paper's reduced g^(4) = 69 +- 2, so both "
                                            "sides of this ratio are transcribed measured values and no library model enters")))
    out.append(ValidationResult("spasibko2017", "enhancement_chi2", passed=judge(PROTOCOLS["spasibko2017"], "enhancement_chi2", chi2=chi2)[0], computed=float(chi2),
                                expected="chi2 < 5.99 (2 dof, 95%)",
                                detail=f"over the {n_pred} enhancements the library predicts; the fourth harmonic carries no prediction"))
    # (3) harmonic bunching for ideal BSV (theory 184 for FHG; measured 110 +- 20 at reduced g4)
    g2_fh = float(g_model(8) / g_model(4) ** 2)
    out.append(ValidationResult("spasibko2017", "fhg_bunching_ideal_bsv", passed=bool(abs(g2_fh - 184) < 1),
                                computed=g2_fh, expected="184 (paper's theoretical value for ideal BSV)",
                                detail="measured 110 +- 20 was obtained with degraded g^(4) = 69; not compared quantitatively"))
    return out


def _prabhu2026_validator() -> list[ValidationResult]:
    """Dynamical-symmetry selection rule of the classical bicircular field
    (analytic, envelope-limited), helicity alternation, and the activation of
    a forbidden order by a linear admixture of the quantum mode (signature)."""
    from ..applications import forbidden_harmonic_spectrum
    from ..media import BicircularDriver, SBEMedium, gapped_graphene, vector_response
    w = 0.057
    med = SBEMedium(gapped_graphene(m=0.03), n_k=12, T2=100.0, dt_max=0.25, grid="lattice")
    kw = dict(orders=range(1, 8), n_cycles=6, pts_per_cycle=50)
    coh = forbidden_harmonic_spectrum(BicircularDriver(0.012, 0.012, w), med, **kw)
    r3 = coh["forbidden_ratio"][3]["photon_counting"]
    r6 = coh["forbidden_ratio"][6]["photon_counting"]
    out = [ValidationResult("prabhu2026", "bicircular_selection_rule", passed=bool(r3 < 2e-2 and r6 < 5e-2),
                            computed=float(max(r3, r6)), expected="forbidden 3n orders < 2-5 % of their allowed neighbours (envelope-limited floor)",
                            detail=("C3-symmetric lattice grid of 12 x 12 points; classical counter-rotating omega/2omega field, a six-cycle "
                                    f"pulse with two-cycle ramps: H3 {r3:.4e} and H6 {r6:.4e} of their stronger allowed neighbour"))]
    c = coh["helicity_contrast"]
    ok = bool(c[1] > 0.9 and c[4] > 0.8 and c[7] > 0.5 and c[2] < -0.9 and c[5] < -0.5)
    out.append(ValidationResult("prabhu2026", "allowed_helicity_alternation", passed=ok, computed=float(min(c[1], c[4], -c[2], -c[5])),
                                expected="sigma+ for 3n+1 and sigma- for 3n-1 (contrast magnitude > 0.5)",
                                detail=("helicity-resolved spectra of the same run: contrasts "
                                        + ", ".join(f"{c[q]:+.3f}" for q in (1, 2, 4, 5, 7)) + " at the orders 1, 2, 4, 5, 7")))
    d = BicircularDriver(0.012, 0.012, w, quantum_frequency=2, quantum_polarization="linear_x")
    T = 2 * np.pi / w
    t = np.linspace(0.0, 6 * T, 6 * 50, endpoint=False)
    adm = vector_response(med, d.field(t, 6, delta=0.006), t, w, range(1, 8))
    act = adm["yield"][6] / max(adm["yield"][5], adm["yield"][7]) / max(r6, 1e-300)
    act3 = adm["yield"][3] / max(adm["yield"][2], adm["yield"][4]) / max(r3, 1e-300)
    out.append(ValidationResult("prabhu2026", "forbidden_order_activation", passed=bool(act > 2.0), computed=float(act),
                                expected="H6 ratio raised by > 2x by a linear admixture of half the field amplitude",
                                detail=("symmetry broken by a component with a different polarization profile: the admixture "
                                        f"raises the H6 ratio {act:.2f} times and the H3 ratio {act3:.2f} times")))
    # pristine graphene, the same field: its inversion symmetry forbids the second-order process w + 2w -> 3w, which
    # leaves H3 near its floor where the three-fold crystal without inversion opens it; H6 opens in both
    flat = SBEMedium(gapped_graphene(m=0.0), n_k=12, T2=100.0, dt_max=0.25, grid="lattice")
    y0 = vector_response(flat, d.field(t, 6, delta=0.0), t, w, range(1, 8))["yield"]
    y1 = vector_response(flat, d.field(t, 6, delta=0.006), t, w, range(1, 8))["yield"]
    p3 = (y1[3] / max(y1[2], y1[4])) / (y0[3] / max(y0[2], y0[4]))
    p6 = (y1[6] / max(y1[5], y1[7])) / (y0[6] / max(y0[5], y0[7]))
    out.append(ValidationResult("prabhu2026", "inversion_keeps_h3_near_its_floor", passed=bool(p6 > 2.0 and p3 < 2.0 and p3 < act3),
                                computed=float(p3), expected="in pristine graphene the admixture raises the H6 ratio more than twofold and the H3 ratio less than twofold, and less than in gapped graphene",
                                detail=(f"pristine graphene, the same field and grid: the admixture changes the H3 ratio {p3:.2f} times and "
                                        f"the H6 ratio {p6:.2f} times; gapped graphene: H3 {act3:.2f} times")))
    # exact Gaussian moments of the quadratic yield: chi-square(1) limit g2 = 3 for one dominant quadrature and no floor
    # amplitude, and its departure once the fluctuation response interferes with a classical floor
    from ..applications import gaussian_yield_moments
    rng = np.random.default_rng(11)
    A = rng.normal(size=9) + 1j * rng.normal(size=9)
    pure = gaussian_yield_moments(np.zeros(9), A, np.zeros(9), 2e-3, 0.0)
    mixed = gaussian_yield_moments(0.3 * A, A, np.zeros(9), 2e-3, 0.0, n_samples=200000, rng=np.random.default_rng(1))
    out.append(ValidationResult("prabhu2026", "chi_square_limit_of_activated_g2",
                                passed=bool(abs(pure["g2_activated"] - 3.0) < 1e-12 and pure["one_quadrature_limit_valid"]
                                            and mixed["var_interference"] > 0 and abs(mixed["mc"]["var_yield"] / mixed["var_yield"] - 1) < 0.03),
                                computed=float(pure["g2_activated"]), expected=3.0, uncertainty=1e-12,
                                detail=(f"rank-one response without floor: g2 = {pure['g2_activated']:.12f}; with a coherent floor the interference "
                                        f"term is {mixed['var_interference']:.3e} of variance {mixed['var_yield']:.3e} (Monte Carlo agrees to "
                                        f"{100 * abs(mixed['mc']['var_yield'] / mixed['var_yield'] - 1):.1f}%)")))
    # the classical floor is the leakage of the pulse's ends: it falls with the pulse length (pristine graphene, a finer grid)
    pristine = SBEMedium(gapped_graphene(m=0.0), n_k=18, T2=100.0, dt_max=0.25, grid="lattice")
    r8, r12 = (forbidden_harmonic_spectrum(BicircularDriver(0.004, 0.004, w), pristine, orders=(2, 3, 4), n_cycles=nc,
                                           pts_per_cycle=60)["forbidden_ratio"][3]["photon_counting"] for nc in (8, 12))
    out.append(ValidationResult("prabhu2026", "classical_floor_falls_with_the_pulse_length", passed=bool(r12 < r8 and r12 < 2e-3),
                                computed=float(r12 / r8), expected="the H3 floor of the classical field falls from eight cycles to twelve, below 2e-3",
                                detail=("pristine graphene, E1 = E2 = 0.004 a.u., 18 x 18 points, two-cycle ramps: H3 over its stronger "
                                        f"neighbour {r8:.4e} for a pulse of eight cycles and {r12:.4e} for twelve")))
    out += _bicircular_ensembles()
    return out


def _bicircular_ensembles() -> list[ValidationResult]:
    """The stored ensembles of the forbidden harmonics (benchmarks/data/engines/bicircular_fluctuations.json, written by
    docs/bicircular_fluctuations.py): a squeezed-vacuum mode on the bicircular field of gapped graphene opens the
    forbidden orders beyond the numerical floor of the classical field and beyond the mean field of the same shots, on
    k grids refined until the ratios settle; the classical field's forbidden orders fall with every refinement."""
    import json
    import os
    path = os.path.join(os.path.dirname(__file__), "data", "engines", "bicircular_fluctuations.json")
    with open(path, encoding="utf-8") as fh:
        ens = json.load(fh)

    def ratio(y: dict, q: int) -> float:
        return float(y[str(q)]) / max(float(y[str(q - 1)]), float(y[str(q + 1)]))

    sq = {int(r["n_k"]): r for r in ens["squeezed"]}
    cl = {int(r["n_k"]): r for r in ens["classical"] if float(r["dt_max"]) == 0.25}
    half = [r for r in ens["classical"] if float(r["dt_max"]) < 0.25]
    fine = max(sq)
    coarse = max(k for k in sq if k < fine)
    pc = {q: ratio(sq[fine]["yield_photon_counting"], q) for q in (3, 6)}
    mf = {q: ratio(sq[fine]["yield_mean_field"], q) for q in (3, 6)}
    floor = {q: ratio(cl[fine]["yield_photon_counting"], q) for q in (3, 6)}
    change = {q: abs(ratio(sq[coarse]["yield_photon_counting"], q) / pc[q] - 1.0) for q in (3, 6)}
    above = min(min(pc[q] / floor[q], pc[q] / mf[q]) for q in (3, 6))
    out = [ValidationResult(
        "prabhu2026", "squeezed_fluctuations_open_the_forbidden_orders",
        passed=bool(above > _BICIRCULAR_ABOVE and max(change.values()) < _BICIRCULAR_SETTLED), computed=float(above),
        expected=f"photon counting above {_BICIRCULAR_ABOVE:g} times both the classical floor and the mean field at "
                 f"H3 and H6, changed by less than {100 * _BICIRCULAR_SETTLED:.0f} % from the coarser grid",
        detail=(f"{sq[fine]['shots']} shots on {fine} x {fine} points: H3 and H6 carry {100 * pc[3]:.3g} % and "
                f"{100 * pc[6]:.3g} % of their stronger allowed neighbour in photon counting ({100 * change[3]:.0f} % and "
                f"{100 * change[6]:.0f} % from {coarse} x {coarse}), {100 * mf[3]:.2g} % and {100 * mf[6]:.2g} % in the "
                f"mean field of the same shots, and the classical field {100 * floor[3]:.2g} % and {100 * floor[6]:.2g} %"))]
    grids = sorted(cl)
    h6 = [ratio(cl[k]["yield_photon_counting"], 6) for k in grids]
    h3 = [ratio(cl[k]["yield_photon_counting"], 3) for k in grids]
    dt = (abs(ratio(half[0]["yield_photon_counting"], 6) / h6[-1] - 1.0) if half else float("nan"))
    fall = min(h6[0] / h6[-1], h3[0] / h3[-1])
    out.append(ValidationResult(
        "prabhu2026", "the_classical_forbidden_orders_are_a_numerical_floor",
        passed=bool(fall > _BICIRCULAR_FLOOR_FALL and h6[-1] < pc[6] and h3[-1] < pc[3]), computed=float(fall),
        expected=f"the classical H3 and H6 fall more than {_BICIRCULAR_FLOOR_FALL:g} times from the coarsest grid to the "
                 "finest, below the squeezed ensemble's",
        detail=(f"classical H6 over its stronger neighbour on {', '.join(f'{k}' for k in grids)} points a side: "
                + ", ".join(f"{100 * v:.2g} %" for v in h6) + f"; H3 {100 * h3[0]:.2g} % to {100 * h3[-1]:.2g} %"
                + (f"; half the time step on {grids[-1]} points changes H6 by {100 * dt:.0f} %" if half else ""))))
    return out


#: the thresholds of the stored bicircular ensembles (prabhu2026): how far photon counting lies above the classical floor
#: and the mean field, how little it may change from the coarser grid, how far the classical floor falls with the grid
_BICIRCULAR_ABOVE, _BICIRCULAR_SETTLED, _BICIRCULAR_FLOOR_FALL = 3.0, 0.3, 5.0


def _lange2026ssh_validator() -> list[ValidationResult]:
    """Closed forms of the SSH chain (winding, edge states, gap) and the
    quantum-optical signatures of the preprint (squeezing near the gap in
    both phases, size-dependent discrimination by squeezing but not by the
    spectrum)."""
    from ..media import SSHChain
    from ..media.sbe_multiband import harmonic_yields
    from ..qed import squeezing_spectrum
    top, triv = SSHChain(n_cells=10, v=0.06, w=0.10), SSHChain(n_cells=10, v=0.10, w=0.06)
    e_top, e_tr = top.edge_states(), triv.edge_states()
    out = [ValidationResult("lange2026ssh", "winding_and_edge_states", passed=bool(top.winding_number() == 1 and triv.winding_number() == 0 and e_top["n_edge"] == 2 and e_tr["n_edge"] == 0),
                            computed=float(top.winding_number()), expected="nu = 1 with two in-gap states (topological), nu = 0 with none (trivial)", detail="bulk winding of v + w e^{ika}; open-chain eigenvalues")]
    scale = abs(e_top["edge_energies"][0]) / (0.10 * (1 - 0.6**2) * 0.6**10)
    out.append(ValidationResult("lange2026ssh", "edge_energy_scaling", passed=bool(0.8 < scale < 1.25 and abs(e_top["gap"] - 0.08) < 1e-12),
                                computed=float(scale), expected="edge-state splitting w(1 - (v/w)^2)(v/w)^N to 25 %, gap 2|v-w|", detail="closed forms of the SSH chain"))
    w = 0.02
    grid = np.linspace(2.5 * w, 5.5 * w, 25)
    g = 0.05
    res = {}
    for N in (6, 30):
        for lab, (v, ww) in (("topological", (0.06, 0.10)), ("trivial", (0.10, 0.06))):
            ch = SSHChain(n_cells=N, v=v, w=ww)
            sq = squeezing_spectrum(ch, 0.002, w, grid, coupling=g, n_cycles=4, pts_per_cycle=60, gauge="length")
            res[(N, lab)] = {"coef": float(np.max((sq["abs_m"] - sq["n"]) / g**2)),
                             "ordered": sq["states"][0].get("pair_moment", "unordered"),
                             "h3": harmonic_yields({"harmonics": sq["harmonics"], "spectrum": sq["spectrum"]}, (3,))[3]}
    both = res[(30, "topological")]["coef"] > 0 and res[(30, "trivial")]["coef"] > 0 and res[(30, "topological")]["ordered"] == "time-ordered"
    out.append(ValidationResult("lange2026ssh", "squeezing_near_gap_both_phases", passed=bool(both),
                                computed=float(min(res[(30, "topological")]["coef"], res[(30, "trivial")]["coef"])),
                                expected="positive second-order squeezing coefficient (|m| - n)/g^2 near the gap in both phases (30 cells), time-ordered pair moment",
                                detail=f"coefficients {res[(30, 'topological')]['coef']:.3f} (topological) and {res[(30, 'trivial')]['coef']:.3f} (trivial)"))
    r6 = res[(6, "topological")]["coef"] / max(res[(6, "trivial")]["coef"], 1e-12)
    r30 = res[(30, "topological")]["coef"] / max(res[(30, "trivial")]["coef"], 1e-12)
    # both contrasts are carried by the edge states of the open chain: they fall with the length, and on a ring with
    # uniform site spacing the two phases are the same Hamiltonian relabelled, so every bulk observable coincides
    h3 = {}
    for N in (10, 20, 40):
        for lab, (v, ww) in (("topological", (0.06, 0.10)), ("trivial", (0.10, 0.06))):
            sq = squeezing_spectrum(SSHChain(n_cells=N, v=v, w=ww), 0.002, w, grid, coupling=g, n_cycles=4, pts_per_cycle=60, gauge="length")
            h3[(N, lab)] = harmonic_yields({"harmonics": sq["harmonics"], "spectrum": sq["spectrum"]}, (3,))[3]
    dec = [float(np.log10(h3[(N, "topological")] / h3[(N, "trivial")])) for N in (10, 20, 40)]
    ring = []
    for v, ww in ((0.06, 0.10), (0.10, 0.06)):
        sq = squeezing_spectrum(SSHChain(n_cells=20, v=v, w=ww, periodic=True), 0.002, w, grid, coupling=g, n_cycles=4, pts_per_cycle=60, gauge="velocity")
        ring.append(harmonic_yields({"harmonics": sq["harmonics"], "spectrum": sq["spectrum"]}, (3,))[3])
    ring_dev = abs(ring[0] / ring[1] - 1)
    ok = r6 > 10 * r30 and dec[0] > dec[1] > dec[2] and dec[2] < 1.0 and ring_dev < 1e-9
    out.append(ValidationResult("lange2026ssh", "size_dependent_discrimination", passed=bool(ok),
                                computed=float(r6 / max(r30, 1e-12)),
                                expected="both contrasts are edge effects: the squeezing ratio falls by > 10x from 6 to 30 cells, the H3 spectral contrast falls with the length (below one decade at 40 cells), and a ring with uniform spacing gives identical yields in the two phases",
                                detail=f"squeezing ratio {r6:.1f} (6 cells) vs {r30:.2f} (30 cells); H3 contrast {dec[0]:.2f}, {dec[1]:.2f}, {dec[2]:.2f} decades at 10, 20, 40 cells; ring yields equal to {ring_dev:.0e}"))
    return out


def _liu2026_validator() -> list[ValidationResult]:
    """Closed-form limits of the fluctuation-operator expansion and its
    validity edge."""
    from ..media import GasJet
    from ..qhhg import (
        driver_covariance,
        fluctuation_hhg,
        harmonic_correlations,
        hhg_spectrum_fluctuation,
        ordering_comparison,
        response_derivatives,
    )
    from ..states import GaussianState
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    orders = (3, 5, 7, 9, 11)
    d = response_derivatives(GasJet(0.5), E0, w, orders, n_cycles=6, pts_per_cycle=100)
    coh = driver_covariance(GaussianState.coherent(100.0))                   # nbar = 1e4
    s_coh = hhg_spectrum_fluctuation(d, coh["C"])
    dev_q = np.abs(s_coh["spectrum"] - s_coh["coherent_only"]) / s_coh["coherent_only"]
    rel = float(np.max(dev_q))
    smooth = float(np.max(dev_q[[i for i, q in enumerate(orders) if q != 7]]))    # H7 sits near an interference minimum
    # the vacuum term is of first order in the covariance: a hundredth of it with a hundred times the photons
    s_bright = hhg_spectrum_fluctuation(d, driver_covariance(GaussianState.coherent(1000.0))["C"])
    scal = float(np.max(np.abs((s_coh["spectrum"] - s_coh["coherent_only"]) / (s_bright["spectrum"] - s_bright["coherent_only"]) / 100.0 - 1.0)))
    out = [ValidationResult("liu2026", "coherent_limit_vacuum_term",
                            passed=bool(smooth < 0.05 and rel < 0.15 and scal < 1e-6 and s_coh["valid"]), computed=rel,
                            expected="the spectrum differs from the classical one by the vacuum contribution, of order 1/nbar: below 5 % at "
                                     "nbar = 1e4 at H3, H5, H9 and H11 and below 15 % at H7, whose response is steepest",
                            detail=f"operator expansion to first order in the covariance, coherent driver: {100 * dev_q[2]:.1f} % at H7, at most "
                                   f"{100 * smooth:.1f} % at the other orders of H3-H11; estimated neglected order {s_coh['expansion_ratio']:.1e} "
                                   "of the spectrum")]
    # linear-response inheritance: g2 - 1 = (2 p_q)^2 Var(dq) for a thermal-like small amplitude variance
    from ..qhhg import inheritance_closed_form
    C = np.diag([1e-4, 0.0])
    corr = harmonic_correlations(d, C, n_samples=200000, rng=np.random.default_rng(1), method="sampled")
    pred = inheritance_closed_form(d, 1e-4)
    dev = float(np.max(np.abs((corr["g2_intra"] - 1) - (pred - 1)) / np.maximum(pred - 1, 1e-12)))
    out.append(ValidationResult("liu2026", "inheritance_linear_response", passed=bool(dev < 0.15), computed=dev,
                                expected="sampled g2 - 1 equals the Isserlis closed form of the linearized amplitude to 15 % (Var = 1e-4)", detail="linearized Gaussian harmonic amplitudes"))
    oc = ordering_comparison(10.0)
    out.append(ValidationResult("liu2026", "moment_ordering_squeezed_vacuum", passed=bool(abs(oc["g2_exact"] - 3.1) < 1e-12 and abs(oc["g2_husimi"] - 32 / 11) < 1e-12),
                                computed=float(oc["difference"]), expected="3 + 1/nbar versus (3nbar + 2)/(nbar + 1): difference 0.191 at nbar = 10", detail="normal versus anti-normal ordering"))
    st = GaussianState.squeezed_vacuum(1.0).displaced(10.0)                  # nbar = 100, phase anti-squeezed: large relative fluctuations
    ge = fluctuation_hhg(GasJet(0.5), st, w, orders, route="gaussian_expansion", E0=E0, n_cycles=6, pts_per_cycle=100)
    out.append(ValidationResult("liu2026", "validity_edge_large_fluctuations", passed=bool(not ge["valid"] and ge["expansion_ratio"] > 1.0), computed=float(ge["expansion_ratio"]),
                                expected="expansion ratio > 1 (flagged invalid) for nbar = 100 with r = 1",
                                detail="largest ratio over H3-H11 of the estimated second order (the mean of the squared second-order amplitude) to the "
                                       f"first-order spectrum; phase fluctuations of {float(np.sqrt(ge['C'][1, 1])):.3f} rad"))
    return out


def _riveradean2026_validator() -> list[ValidationResult]:
    """Channel-composition closed form, coherent-driver identity, the decoherence signatures of node-resolved
    quantized propagation, and the harmonics along the medium: the Constant formula for one node of fixed ionization,
    a harmonic below the ionization threshold of the gas (not absorbed) and one above it (absorbed)."""
    from ..drivers import BSVDriver, CoherentDriver
    from ..dynamics import self_consistent_driver
    from ..media import GasJet
    from ..propagation import channel_composition_check, harmonic_nonclassicality_vs_length, propagate_driver_state
    from ..propagation.phasematching import (
        RHO_ATM,
        absorption_length,
        constant_yield,
        critical_ionization,
        delta_k_budget,
        xuv_cross_section,
    )
    from ..qhhg.fluctuation_operator import response_derivatives
    from ..states import GaussianState
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.5e14)
    n_au = 3e-6
    L = 1.89e6
    a_m = 5.29177210903e-11                                                       # the atomic unit of length (m)
    # the driver's photon number puts the nodes' noise into the units of their means; 2e12 photons per pulse, the
    # presets' assumption; twelve intensity nodes, with which the exit coherence of single-mode BSV is converged
    kw = dict(n_slices=6, n_samples=12, n_cycles=6, pts_per_cycle=100, n_photons=2e12)
    cc = channel_composition_check([0.9, 0.8, 0.95, 0.7], [0.1, -0.2, 0.3, 0.05], GaussianState.squeezed_vacuum(0.5).cov)
    out = [ValidationResult("riveradean2026", "channel_composition_closed_form", passed=bool(cc["max_abs_difference"] < 1e-12), computed=cc["max_abs_difference"],
                            expected="composed slice channels equal one channel with the product transmission and summed phase (< 1e-12)", detail="Gaussian loss/rotation channels")]
    coh = propagate_driver_state(CoherentDriver(), GasJet(0.5), E0, w, n_au, L, **kw)["history"]
    out.append(ValidationResult("riveradean2026", "coherent_driver_stays_pure", passed=bool(abs(coh["purity"][-1] - 1) < 1e-9 and abs(coh["coherence"][-1] - 1) < 1e-9 and coh["mean_transmission"][-1] < 1),
                                computed=float(coh["purity"][-1]), expected="purity and coherence 1 with a transmission below one", detail="single node: loss and phase without dephasing"))
    t_coh = float(coh["mean_transmission"][-1])
    mf = self_consistent_driver(GasJet(0.5), E0, w, n_au, L, n_slices=6, n_cycles=6, pts_per_cycle=100)
    out.append(ValidationResult("riveradean2026", "coherent_driver_loses_the_energy_of_its_ionization", passed=bool(0 < 1 - t_coh < 0.1 and abs((1 - t_coh) / mf["energy_loss_fraction"] - 1) < 0.2),
                                computed=t_coh, expected="a transmission below one, its loss within 20 % of the mean-field back-action engine's",
                                detail=f"loss {1 - t_coh:.4f} against {mf['energy_loss_fraction']:.4f} (dynamics.self_consistent_driver); the ionization fraction falls from {coh['ion_nodes'][0, 0]:.4f} to {coh['ion_nodes'][-1, 0]:.4f} along the medium"))
    h1 = propagate_driver_state(BSVDriver(1), GasJet(0.5), E0, w, n_au, L, **kw)["history"]
    h4 = propagate_driver_state(BSVDriver(4), GasJet(0.5), E0, w, n_au, L, **kw)["history"]
    mono = bool(h1["coherence"][-1] < 0.6 * h1["coherence"][0] and h1["purity"][-1] < h1["purity"][0] and h1["phase_spread"][-1] > 0.5)
    out.append(ValidationResult("riveradean2026", "bsv_decoherence_with_length", passed=mono, computed=float(h1["coherence"][-1]),
                                expected="coherence factor at the exit below 0.6 of its value after the first slice, purity falling and the node phase spread above 0.5 rad over 0.1 mm at 2e19 cm^-3",
                                detail=f"coherence factor {h1['coherence'][0]:.3f} after the first of six slices and {h1['coherence'][-1]:.3f} at the exit (one at the entrance); phase spread {h1['phase_spread'][-1]:.2f} rad"))
    h1d = propagate_driver_state(BSVDriver(1), GasJet(0.5), E0, w, n_au, L, **{**kw, "n_samples": 24})["history"]
    out.append(ValidationResult("riveradean2026", "bsv_coherence_converged_in_the_intensity_nodes", passed=bool(abs(h1d["coherence"][-1] - h1["coherence"][-1]) < 0.01),
                                computed=float(h1d["coherence"][-1]), expected="exit coherence factor with 24 intensity nodes within 0.01 of that with 12",
                                detail=f"{h1['coherence'][-1]:.4f} with 12 nodes, {h1d['coherence'][-1]:.4f} with 24"))
    out.append(ValidationResult("riveradean2026", "node_phases_fan_out_along_the_medium", passed=bool(np.all(np.diff(h1["phase_spread"]) > 0) and h1["phase_spread"][-1] > 0.5),
                                computed=float(h1["phase_spread"][-1]), expected="the spread of the nodes' plasma phases grows with every slice and exceeds 0.5 rad at the exit",
                                detail=f"single-mode BSV: {h1['phase_spread'][0]:.2f} rad after the first slice, {h1['phase_spread'][-1]:.2f} rad at the exit"))
    out.append(ValidationResult("riveradean2026", "narrow_distribution_decoheres_less", passed=bool(h4["coherence"][-1] > h1["coherence"][-1] and h4["phase_spread"][-1] < h1["phase_spread"][-1]),
                                computed=float(h4["coherence"][-1] - h1["coherence"][-1]), expected="M = 4 keeps more coherence and a smaller phase spread than M = 1", detail="node-resolved plasma phases"))

    # the harmonics.  One node of fixed ionization against the Constant formula: a medium whose ionization fraction is
    # fixed and whose dipole is the q-th power of the field, so that neither the mismatch nor the single-atom amplitude
    # changes along the medium but for the energy the driver loses (pulses of 2000 cycles keep that below 0.1 %)
    class _FixedIonization:
        Ip = 0.5

        def __init__(self, eta, power):
            self.eta, self.power = float(eta), int(power)

        def response(self, E, omega, n_cycles=6.0, pts_per_cycle=100, field_fn=None, **_):
            T = n_cycles * 2 * np.pi / omega
            t = np.linspace(0.0, T, int(n_cycles * pts_per_cycle) + 1)
            f = field_fn(t) if field_fn is not None else E * np.sin(np.pi * t / T) ** 2 * np.cos(omega * t)
            return {"t": t, "dipole": (f / 0.05) ** self.power, "ionization_fraction": self.eta}

    long_pulse = dict(n_cycles=2000, pts_per_cycle=64)
    dev, cases = 0.0, []
    for q, eta, p_bar, length_m in ((3, 0.08, 1.0, 3e-4), (13, 0.03, 0.3, 2e-4)):
        fixed = _FixedIonization(eta, q)
        a0 = response_derivatives(fixed, E0, w, [q], **long_pulse)["alpha0"][0]
        budget = delta_k_budget(q, gas="Ar", pressure_bar=p_bar, wavelength_nm=800.0, ionization_fraction=eta)
        l_abs = absorption_length(p_bar * RHO_ATM, xuv_cross_section("Ar", q * 27.211386 * w))
        run = harmonic_nonclassicality_vs_length(CoherentDriver(), fixed, E0, w, p_bar * RHO_ATM * a_m**3, length_m / a_m, orders=(q,), n_slices=6, n_samples=1,
                                                 pressure_bar=p_bar, **long_pulse)
        ref = np.array([constant_yield(z * a_m, l_abs, budget["coherence_length"]) for z in run["z"]]) / length_m**2
        dev = max(dev, float(np.max(np.abs(run[q]["yield"] / (abs(a0) ** 2 * ref) - 1))))
        cases.append(f"H{q} at {100 * eta:g} % ionization: mismatch {budget['total'] * length_m:+.2f} rad, " + ("no absorption" if np.isinf(l_abs) else f"{length_m / l_abs:.1f} absorption lengths"))
    out.append(ValidationResult("riveradean2026", "harmonic_of_one_node_follows_the_constant_formula", passed=bool(dev < 5e-3), computed=dev,
                                expected="yield along the medium within 5e-3 of |a0|^2 F(z)/L^2, F the Constant formula with the mismatch of delta_k_budget (the driver's plasma dispersion once) and the absorption length of xuv_cross_section",
                                detail="one node of fixed ionization, six slices; " + "; ".join(cases) + "; the deviation is the change of the single-atom amplitude by the energy the driver loses"))
    sq = GaussianState.squeezed_vacuum(1.0).displaced(100.0)
    hkw = dict(orders=(3, 15), n_samples=1, driver_state=sq, coupling=300.0, n_cycles=6, pts_per_cycle=100)
    lo = harmonic_nonclassicality_vs_length(CoherentDriver(), GasJet(0.5), E0, w, n_au, L, n_slices=6, **hkw)
    hi = harmonic_nonclassicality_vs_length(CoherentDriver(), GasJet(0.5), E0, w, 30 * n_au, L, n_slices=24, **hkw)
    lo3, lo15, hi3, hi15 = lo[3], lo[15], hi[3], hi[15]
    grow3, grow15 = float(lo3["yield"][-1] / lo3["yield"][0]), float(lo15["yield"][-1] / lo15["yield"][0])
    out.append(ValidationResult("riveradean2026", "harmonic_below_the_ionization_threshold_is_not_absorbed", passed=bool(np.isinf(lo3["absorption_length"]) and 30 < grow3 <= 36),
                                computed=grow3, expected="no absorption length, and a yield that grows more than 30-fold from the first of six slices to the exit (36 for a lossless, phase-matched build-up)",
                                detail="H3 of 800 nm, 4.65 eV, below argon's 15.76 eV, at 2e19 cm^-3"))
    sq3 = 0.5 - lo3["min_variance"]
    out.append(ValidationResult("riveradean2026", "squeezing_of_the_unabsorbed_harmonic_grows_with_the_medium", passed=bool(np.all(np.diff(sq3) > 0) and lo3["squeezed_at_exit"] and lo3["mandel_q"][-1] < 0),
                                computed=float(lo3["min_variance"][-1]), expected="minimum variance of H3 of an amplitude-squeezed driver below 1/2 and falling with every slice at 2e19 cm^-3",
                                detail=f"1/2 - V_min from {sq3[0]:.4f} after the first slice to {sq3[-1]:.4f} at the exit ({10 * np.log10(2 * lo3['min_variance'][-1]):.2f} dB); r = 1, 1e4 photons, coupling 300"))
    l15 = float(lo15["absorption_length"] * a_m)
    out.append(ValidationResult("riveradean2026", "absorbed_harmonic_saturates_within_the_medium", passed=bool(np.isfinite(l15) and L * a_m > 3 * l15 and grow15 < 6),
                                computed=grow15, expected="a medium longer than three absorption lengths, and a yield that grows less than 6-fold from the first of six slices to the exit",
                                detail=f"H15, 23.2 eV, above argon's threshold: L_abs = {1e6 * l15:.1f} um in a medium of {1e6 * L * a_m:.0f} um"))
    sq15 = 0.5 - lo15["min_variance"]
    out.append(ValidationResult("riveradean2026", "absorption_caps_the_squeezing_of_the_absorbed_harmonic", passed=bool(np.all(sq15 > 0) and sq15[-1] - sq15[-2] < 0.1 * sq15[-1] and sq15[-1] / sq15[0] < 6),
                                computed=float(sq15[-1]), expected="1/2 - V_min of H15 positive and saturated: the last sixth of the medium adds less than a tenth of it",
                                detail=f"1/2 - V_min from {sq15[0]:.2e} after the first slice to {sq15[-1]:.2e} at the exit, where H3's is {sq3[-1]:.2e}"))
    eta_hi = hi["driver"]["history"]["ion_nodes"][:, 0]
    eta_c = critical_ionization("Ar")
    v3 = hi3["min_variance"]
    out.append(ValidationResult("riveradean2026", "phase_mismatch_bounds_the_unabsorbed_harmonic",
                                passed=bool(np.any(np.diff(v3) > 0) and 0 < 0.5 - v3[-1] < sq3[-1] and eta_hi[0] > eta_c > eta_hi[-1] and 0.5 - hi15["min_variance"][-1] < 1e-6),
                                computed=float(v3[-1]), expected="at 30 times the density the minimum variance of H3 oscillates along the medium and ends nearer 1/2 than at 2e19 cm^-3, the mismatch changing sign as the ionization falls through the critical value; H15's squeezing below 1e-6",
                                detail=f"24 slices: V_min of H3 between {v3.min():.4f} and {v3[int(np.argmin(v3)):].max():.4f} after its first minimum, {v3[-1]:.4f} at the exit; ionization fraction {eta_hi[0]:.3f} to {eta_hi[-1]:.3f} "
                                       f"across the critical {eta_c:.3f}, the driver's transmission {hi['driver']['history']['mean_transmission'][-1]:.2f}; H15 (L_abs = {1e6 * hi15['absorption_length'] * a_m:.2f} um): 1/2 - V_min = {0.5 - hi15['min_variance'][-1]:.1e}"))
    return out


def _jiang2026_validator() -> list[ValidationResult]:
    """Closed-form intensity moments, the inferred effective nonlinearity of
    the measured boost, and the tail ordering of the tunnelling boost."""
    from ..drivers import BSVDriver, CoherentDriver, ThermalDriver
    from ..semiclassical import infer_nonlinearity_from_boost, multiphoton_boost, qadk_rate
    from ..utils import intensity_wcm2_to_E0_au
    m1 = [multiphoton_boost(BSVDriver(1), n)["boost"] for n in (2, 3, 4)]
    th = multiphoton_boost(ThermalDriver(), 3)["boost"]
    ok = bool(np.allclose(m1, [3.0, 15.0, 105.0]) and np.isclose(th, 6.0) and np.isclose(multiphoton_boost(BSVDriver(4), 5)["boost"], 22.5))
    out = [ValidationResult("jiang2026", "moment_closed_forms", passed=ok, computed=float(multiphoton_boost(BSVDriver(4), 5)["boost"]),
                            expected="(2n-1)!! = 3, 15, 105 (M = 1); n! = 6 (thermal, n = 3); 22.5 (M = 4, n = 5)", detail="multiphoton boost = normalized intensity moment")]
    inf = infer_nonlinearity_from_boost(BSVDriver(4), 23.7)
    out.append(ValidationResult("jiang2026", "effective_nonlinearity_of_boost", passed=bool(inf["bracketed"] and 4.5 < inf["n_photons"] < 5.5), computed=float(inf["n_photons"]),
                                expected="the measured boost 23.7 at g2 = 1.5 corresponds to an effective five-photon nonlinearity (n between 4.5 and 5.5)", detail="inference from the driver's gamma-law moments"))
    Ip = 5.139 / 27.211386
    from ..utils import wavelength_nm_to_omega_au
    w_j = wavelength_nm_to_omega_au(1580.0)
    # QADK states its domain: Keldysh parameter below 1 and the mean field below the barrier-suppression field Ip^2/4.
    # For sodium at 1,580 nm no intensity meets both (gamma < 1 needs E > omega kappa, about 2 E_BSI), so the tail
    # ordering is checked inside the domain, at a quarter and half of E_BSI (the rate does not depend on the
    # wavelength; gamma < 1 there needs 6.3 and 12.6 um), and the published conditions are checked to lie outside it.
    E_bsi = Ip**2 / 4.0
    fields = (0.25 * E_bsi, 0.5 * E_bsi)
    b = [qadk_rate(d, fields[1], Ip)["I_eff_over_I_mean"] for d in (CoherentDriver(), BSVDriver(4), ThermalDriver(), BSVDriver(1))]
    b_lo = qadk_rate(BSVDriver(1), fields[0], Ip)["I_eff_over_I_mean"]
    lam_min = [45.5633525 * float(np.sqrt(2.0 * Ip)) / f for f in fields]            # nm: gamma < 1 beyond these wavelengths
    in_domain = all(qadk_rate(CoherentDriver(), f, Ip)["field_over_bsi_at_mean"] < 1.0 for f in fields)
    bsi_published = qadk_rate(CoherentDriver(), intensity_wcm2_to_E0_au(1e13), Ip)["field_over_bsi_at_mean"]
    gam_low = float(w_j * np.sqrt(2.0 * Ip) / intensity_wcm2_to_E0_au(1e11))
    ok_t = abs(b[0] - 1) < 0.01 and b[0] < b[1] < b[2] < b[3] < b_lo and in_domain and bsi_published > 1.0 and gam_low > 1.0
    out.append(ValidationResult("jiang2026", "tunnelling_boost_tail_ordering", passed=bool(ok_t), computed=float(b[3]),
                                expected="inside QADK's stated domain (sodium, mean field 0.5 E_BSI): coherent 1 < BSV M=4 < thermal < BSV M=1, "
                                         "the boost larger at 0.25 E_BSI; the published conditions lie outside the domain",
                                detail=f"boosts at 0.5 E_BSI ({fields[1] ** 2 * 3.50944758e16:.2e} W/cm^2) {np.round(b, 2)}; M=1 at 0.25 E_BSI: {b_lo:.2f}; "
                                       f"gamma < 1 there needs wavelengths beyond {lam_min[0] / 1e3:.1f} and {lam_min[1] / 1e3:.1f} um; "
                                       f"at 1,580 nm the experiment's 1e13 W/cm^2 is {bsi_published:.2f} E_BSI and 1e11 W/cm^2 has gamma {gam_low:.1f}"))
    # the published conditions (Methods): 1,580 nm, coherent peak intensity about 1e13 W/cm^2 in the interaction region
    gam = float(w_j * np.sqrt(2 * Ip) / intensity_wcm2_to_E0_au(1e13))
    n_thr = int(np.ceil(Ip / w_j))
    ok_g = 0.5 < gam < 2.0 and inf["n_photons"] < n_thr
    out.append(ValidationResult("jiang2026", "keldysh_regime_at_published_conditions", passed=bool(ok_g), computed=gam,
                                expected="gamma of order one; effective nonlinearity below the photon threshold",
                                detail=f"sodium at 1,580 nm and 1e13 W/cm^2: Keldysh parameter {gam:.2f}; ionization needs {n_thr} photons, the boost implies an "
                                       f"effective order {inf['n_photons']:.1f}: the experiment sits between multiphoton and tunnelling ionization"))
    return out


def _heimerl2025_validator() -> list[ValidationResult]:
    """Post-selection picture at a needle tip: plateau cutoffs that grow with
    the selected photon number, a sharp edge under post-selection against a
    smooth shot average, and the cutoff exponent (reference; quantitative
    when the Source-Data curve is attached)."""
    import os

    from ..applications import NanotipMedium, cutoff_energy_scaling, edge_sharpness, postselected_spectra
    from ..applications.nanotip import spectrum_cutoff_energy
    from ..drivers import BSVDriver
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(1600.0)
    tip = NanotipMedium(4.5, enhancement=10.0)
    E0 = intensity_wcm2_to_E0_au(2e11)
    en = np.linspace(0.005, 4.0, 400)
    ps = postselected_spectra(BSVDriver(1), tip, E0, w, en, n_samples=16, n_cycles=4, pts_per_cycle=60)
    bins = [b for b in ps["bins"] if b["cutoff_classical"] < 0.9 * en[-1]]
    # the 5 %-cut-off of each post-selected spectrum (the measure of the experiment, as for the exponent below); the
    # cutoff 10 dB below a plateau level needs a plateau inside its energy window, which the weakest bin does not have
    cut = [spectrum_cutoff_energy(en, b["spectrum"], fraction_of_max=0.05) for b in bins]
    mono = bool(len(cut) >= 3 and all(a < b_ for a, b_ in zip(cut, cut[1:])))
    bsi = float(tip.spectrum(E0, w, en, n_cycles=4, pts_per_cycle=60)["E_local_over_bsi"])
    out = [ValidationResult("heimerl2025", "postselected_cutoffs_grow_with_photon_number", passed=mono, computed=float(cut[-1] / cut[0]) if cut else 0.0,
                            expected="the 5 %-cut-off of the post-selected spectra increases monotonically with the selected photon number",
                            detail=f"5 %-cut-offs (eV) {np.round(np.array(cut) * 27.2, 1)} against the classical cutoffs of the selected amplitudes "
                                   f"{np.round(np.array([b['cutoff_classical'] for b in bins]) * 27.2, 1)}; each shot's emission is counted once, by the "
                                   f"tunnelling weight at the local field, which at the mean is {bsi:.1f} times the barrier-suppression field of the "
                                   f"work function: the weight is the formula's extrapolation there")]
    sharp_sel = float(max(np.median([edge_sharpness(en, b["spectrum"]) for b in bins]), edge_sharpness(en, ps["coherent"])))
    sharp_avg = edge_sharpness(en, ps["shot_averaged"])
    out.append(ValidationResult("heimerl2025", "sharp_edge_only_under_postselection", passed=bool(sharp_sel > 1.3 * sharp_avg), computed=float(sharp_sel / max(sharp_avg, 1e-12)),
                                expected="edge sharpness of single-amplitude (post-selected or coherent) spectra exceeds that of the shot average by > 30 %", detail=f"sharpness {sharp_sel:.3f} vs {sharp_avg:.3f} per eV (16 nodes)"))
    # The measured 0.65 +- 0.2 is the exponent of the 5 %-cut-off of the shot-averaged spectra against the mean pulse
    # energy (Fig. 2b); the post-selected cutoffs grow linearly, as under coherent driving (Fig. 3c). The shot average
    # is a tail average, so its cutoff needs an energy grid that contains it and nodes that resolve the bright shots.
    # the node counts are computed, not quoted
    sweep = {n: cutoff_energy_scaling(BSVDriver(1), tip, [E0 * f for f in (0.8, 1.0, 1.25)], w, np.linspace(0.005, 16.0, 800),
                                      n_samples=n, n_cycles=4, pts_per_cycle=60) for n in (64, 128, 256)}
    sc = sweep[128]
    below = all(s["valid"] and s["valid_coherent"] and s["exponent"] < s["exponent_coherent"] for s in sweep.values())
    data = os.path.join(os.path.dirname(__file__), "data", "heimerl2025_cutoff.csv")
    out.append(ValidationResult("heimerl2025", "cutoff_exponent_reference", passed=bool(sc["valid"] and sc["valid_coherent"] and sc["exponent"] < sc["exponent_coherent"]),
                                computed=float(sc["exponent"]),
                                expected="measured 0.65 +- 0.2 for the 5 %-cut-off of the shot-averaged spectra (reference; quantitative when the Source-Data curve is attached); "
                                         "the model's shot-averaged exponent below its coherent one, which is close to linear",
                                detail=("data attached" if os.path.exists(data) else "no Source-Data curve attached")
                                       + f"; library exponents (5 % of the maximum, 128 nodes): shot-averaged {sc['exponent']:.2f}, coherent {sc['exponent_coherent']:.2f}; "
                                         "the shot-averaged one is a tail average, not converged in the node count ("
                                       + ", ".join(f"{sweep[n]['exponent']:.2f}" for n in (64, 128)) + f" and {sweep[256]['exponent']:.2f} at "
                                         "64, 128 and 256 nodes), while "
                                       + ("every count keeps it below the coherent one" if below
                                          else "not every count keeps it below the coherent one")))
    return out


def _sharapova2020_validator() -> list[ValidationResult]:
    """Low-gain closed form, the separable-source identity, and the
    gain dependence of the mode number, the mode shapes and the marginal."""
    from ..bsv_source import double_gaussian_jsa, gain_dependent_modes, gaussian_jsa, schmidt_spectrum
    om = np.linspace(-4, 4, 60)
    F = double_gaussian_jsa(om, 1.0, 0.25)
    lo = gain_dependent_modes(F, 1e-4, n_z=10)
    an = schmidt_spectrum(1e-4, pump_sigma=1.0, phasematch_sigma=0.25)
    dev = float(max(abs(lo["mode_number_lowgain"] / an["schmidt_K"] - 1), abs(lo["mode_number"][-1] / an["schmidt_K"] - 1)))
    out = [ValidationResult("sharapova2020", "lowgain_schmidt_closed_form", passed=bool(dev < 1e-6), computed=dev,
                            expected="mode number of the z-integrated and of the tiny-gain solution equal (1+mu)/(1-mu) to 1e-6",
                            detail="double-Gaussian joint amplitude, geometric Schmidt spectrum")]
    sep = np.outer(np.exp(-om**2 / 2), np.exp(-om**2 / 2))

    def sepF(z):
        return (sep / np.linalg.norm(sep)).astype(complex)
    sepF.grid = om
    o = gain_dependent_modes(sepF, 3.0, n_z=40)
    ok = bool(abs(o["mode_number"][-1] - 1) < 1e-6 and abs(o["r_k"][-1][0] - 3.0) < 1e-3
              and abs(o["mode_shape_overlap"][0] - 1) < 1e-8 and abs(o["broadening"] - 1) < 1e-6)
    out.append(ValidationResult("sharapova2020", "separable_source_identity", passed=ok, computed=float(o["r_k"][-1][0]),
                                expected="separable amplitude: one mode, r = gain, gain-independent shape and marginal",
                                detail=f"K = {o['mode_number'][-1]:.6f}, overlap = {o['mode_shape_overlap'][0]:.8f}"))
    Fg = gaussian_jsa(om, pump_width=1.0, gvm=3.0)
    ref = gain_dependent_modes(Fg, 1e-3, n_z=40)
    # gain is the dominant-mode squeezing of the first-order solution, independent of the window; 2.1 is the gain 6 of
    # the earlier normalization on this grid (and the marginal width is the central 68 % half-width)
    hi = gain_dependent_modes(Fg, 2.1, n_z=40)
    ident = bool(abs(ref["mode_number"][-1] / ref["mode_number_lowgain"] - 1) < 1e-3 and abs(ref["mode_shape_overlap"][0] - 1) < 1e-4)
    out.append(ValidationResult("sharapova2020", "lowgain_limit_of_the_solver", passed=ident,
                                computed=float(ref["mode_number"][-1] / ref["mode_number_lowgain"]),
                                expected="at negligible gain the evolved modes equal the low-gain modes of the same crystal (ratio 1, overlap 1)",
                                detail="phase-mismatched Gaussian source, group-velocity mismatch 3"))
    drop = float(hi["mode_number"][-1] / ref["mode_number"][-1])
    resh = float(hi["mode_shape_overlap"][0])
    out.append(ValidationResult("sharapova2020", "gain_dependence_of_modes", passed=bool(drop < 0.9 and resh < 0.9 and hi["broadening"] > 1.0),
                                computed=drop, expected="mode number falls, shapes reshape and the marginal broadens between gain 1e-3 and 2.1",
                                detail=f"K ratio {drop:.3f}, dominant-mode overlap {resh:.3f}, broadening {hi['broadening']:.3f}"))
    out.append(ValidationResult("sharapova2020", "bogoliubov_identity", passed=bool(hi["bogoliubov_residual"] < 1e-10),
                                computed=float(hi["bogoliubov_residual"]), expected="UU* - VV* = 1 to 1e-10 along the crystal",
                                detail="Bogoliubov consistency of the frequency-domain transfer"))
    return out


def _thekkadath2024_validator() -> list[ValidationResult]:
    """Time ordering: the commuting limit, the linear growth of the Magnus
    ratio, the improvement of the second-order term, and the gain-induced
    group delay."""
    from ..bsv_source import gain_induced_group_delay, gaussian_jsa, magnus_correction, time_ordering_report
    om = np.linspace(-4, 4, 40)
    sep = np.exp(-om**2 / 2)
    S0 = np.outer(sep, sep) / np.linalg.norm(np.outer(sep, sep))

    def zind(z):
        return S0.astype(complex)
    zind.grid = om
    m0 = magnus_correction(zind, 3.0, n_z=30)
    r0 = time_ordering_report(zind, 3.0, n_z=30)
    out = [ValidationResult("thekkadath2024", "commuting_generators_no_correction",
                            passed=bool(m0["norm_omega2"] < 1e-12 and abs(r0["photon_ratio"] - 1) < 1e-9),
                            computed=float(m0["norm_omega2"]),
                            expected="second Magnus term vanishes and the ordered and unordered solutions coincide for a z-independent joint amplitude",
                            detail=f"photon ratio {r0['photon_ratio']:.10f}, first-order error {r0['error_first_order']:.1e}")]
    F = gaussian_jsa(om, pump_width=1.0, gvm=3.0)
    ratios = np.array([magnus_correction(F, g, n_z=30)["magnus_ratio"] / g for g in (0.5, 1.0, 2.0, 6.0)])
    spread = float(np.max(np.abs(ratios / ratios[0] - 1)))
    out.append(ValidationResult("thekkadath2024", "magnus_ratio_linear_in_gain", passed=bool(spread < 1e-6), computed=spread,
                                expected="the ratio of the second to the first Magnus term is proportional to the gain",
                                detail=f"ratio/gain = {ratios[0]:.4f} over gains 0.5-6"))
    # the gains 0.5, 2 and 6 of the earlier, window-dependent normalization on this grid
    rep = [time_ordering_report(F, g, n_z=30) for g in (0.17, 0.7)]
    imp = [r["error_first_order"] / max(r["error_magnus2"], 1e-30) for r in rep]
    out.append(ValidationResult("thekkadath2024", "magnus2_improves_on_first_order", passed=bool(all(i > 2.0 for i in imp)),
                                computed=float(min(imp)),
                                expected="in the convergent regime the second-order single exponential is closer to the time-ordered solution than the first-order one",
                                detail=f"improvement x{imp[0]:.1f} at ratio {rep[0]['magnus_ratio']:.3f}, x{imp[1]:.1f} at ratio {rep[1]['magnus_ratio']:.3f}"))
    d = [gain_induced_group_delay(F, g, n_z=30)["dominant_delay"] for g in (0.17, 0.7, 2.1)]
    d_un = gain_induced_group_delay(F, 2.1, n_z=30, time_ordering=False)["dominant_delay"]
    grows = bool(abs(d[0]) < abs(d[1]) < abs(d[2]) and abs(d_un) < 1e-6)
    out.append(ValidationResult("thekkadath2024", "gain_induced_group_delay", passed=grows, computed=float(abs(d[2])),
                                expected="the group delay of the dominant mode grows with gain and vanishes without time ordering",
                                detail=f"delays {np.round(d, 4)} at gains 0.17, 0.7, 2.1; unordered {d_un:.1e}"))
    return out


def _manceau2019_validator() -> list[ValidationResult]:
    """Closed-form truncated moments, the existence flags at the measured
    exponent, the Hill estimator round trip and the divergence of the
    sample mean."""
    from ..bsv_source import (
        empirical_mean_instability,
        fit_tail_exponent,
        moment_existence,
        pareto_photon_distribution,
        sample_pareto_photons,
    )
    dev = []
    for beta in (1.31, 2.5, 4.0):
        o = pareto_photon_distribution(beta, 1.0, 1e6, n_points=200000)
        num = float(np.trapezoid(o["pdf"] * o["N"], o["N"]))
        dev.append(abs(num / o["truncated_mean"] - 1))
        dev.append(abs(float(np.trapezoid(o["pdf"], o["N"])) - 1))
    out = [ValidationResult("manceau2019", "truncated_moments_closed_form", passed=bool(max(dev) < 1e-4), computed=float(max(dev)),
                            expected="normalization and truncated mean of P(N) ~ N^-beta agree with quadrature to 1e-4",
                            detail="beta = 1.31, 2.5, 4.0 on [1, 1e6]")]
    m = pareto_photon_distribution(1.31, 1.0, 1e14)
    flags = bool((not m["mean_exists"]) and (not m["variance_exists"]) and (not m["moments_finite"])
                 and moment_existence(4.0, 1)["exists"] and moment_existence(4.0, 2)["exists"])
    out.append(ValidationResult("manceau2019", "indefinite_mean_at_measured_exponent", passed=flags, computed=1.31 - 1.0,
                                expected="at beta = 1.31 (tail index 0.31) neither the mean nor the variance of the untruncated law exists; both exist at beta = 4",
                                detail="a moment of order m exists iff beta > m + 1"))
    rng = np.random.default_rng(1)
    h = fit_tail_exponent(sample_pareto_photons(1.31, 1.0, 1e14, 200000, rng))
    out.append(ValidationResult("manceau2019", "hill_estimator_recovers_the_exponent", passed=bool(abs(h["exponent"] - 1.31) < 0.05),
                                computed=float(h["exponent"]), expected=1.31, uncertainty=0.05,
                                detail=f"Hill estimate {h['exponent']:.4f} +- {h['tail_index_stderr']:.4f} from 2e5 samples, k = {h['k']}"))
    bad = empirical_mean_instability(1.31, (10**3, 10**5), n_repeats=12, rng=rng)
    good = empirical_mean_instability(4.0, (10**3, 10**5), n_repeats=12, rng=rng)
    out.append(ValidationResult("manceau2019", "sample_mean_diverges", passed=bool(bad["growth"] > 10 and abs(good["growth"] - 1) < 0.1),
                                computed=float(bad["growth"]),
                                expected="the median sample mean grows by more than a decade between 1e3 and 1e5 samples at beta = 1.31 and is stable at beta = 4",
                                detail=f"growth {bad['growth']:.1f} vs {good['growth']:.3f}"))
    return out


def _horoshko2019_validator() -> list[ValidationResult]:
    """Multiplicity of the Bloch-Messiah spectrum for twin beams and for a
    degenerate squeezer, and the arm localization of the resolved basis."""
    from ..bsv_source import gaussian_jsa, twin_beam_degeneracy_report
    from ..gaussian_multimode import (
        bloch_messiah_degeneracy,
        resolve_twin_beam_basis,
        squeezer_symplectic,
        two_mode_squeezer_symplectic,
    )
    d1 = bloch_messiah_degeneracy(two_mode_squeezer_symplectic(2, 0, 1, 0.8))
    d0 = bloch_messiah_degeneracy(squeezer_symplectic([0.9, 0.5], [0.0, 0.0]))
    ok = bool(d1["multiplicities"] == [2] and d1["pairwise_degenerate"] and not d1["basis_unique"]
              and d0["multiplicities"] == [1, 1] and d0["basis_unique"])
    out = [ValidationResult("horoshko2019", "twin_beam_eigenvalue_multiplicity", passed=ok, computed=float(d1["max_multiplicity"]),
                            expected="a two-mode squeezer has one doubly degenerate squeezing eigenvalue; a degenerate two-mode squeezer has two simple ones",
                            detail=f"multiplicities {d1['multiplicities']} (twin beam) vs {d0['multiplicities']} (degenerate source)")]
    S = np.eye(8)
    for k, r in enumerate((0.9, 0.5)):
        S = two_mode_squeezer_symplectic(4, k, 2 + k, r) @ S
    d2 = bloch_messiah_degeneracy(S)
    dev = float(np.max(np.abs(np.array(d2["groups"]) - np.array([0.9, 0.5]))))
    out.append(ValidationResult("horoshko2019", "multi_pair_pairwise_degeneracy", passed=bool(d2["multiplicities"] == [2, 2] and dev < 1e-9),
                                computed=dev, expected="two Schmidt pairs give two doubly degenerate eigenvalues at the input squeezing parameters",
                                detail=f"groups {np.round(d2['groups'], 6).tolist()}"))
    res = resolve_twin_beam_basis(S, n_signal=2)
    w = np.abs(res["arm_weights"])
    out.append(ValidationResult("horoshko2019", "resolved_basis_is_arm_localized",
                                passed=bool(res["arm_localized"] and res["orthogonality_error"] < 1e-10),
                                computed=float(np.max(np.minimum(w, np.abs(1 - w)))),
                                expected="after resolution every supermode is localized in one arm (signal weight near one or zero) and the basis stays orthogonal",
                                detail=f"arm weights {np.round(res['arm_weights'], 4).tolist()}"))
    om = np.linspace(-4, 4, 24)
    rep = twin_beam_degeneracy_report(gaussian_jsa(om, pump_width=1.0, gvm=3.0), 2.0, n_z=20)
    lead = rep["multiplicities"][:4]
    out.append(ValidationResult("horoshko2019", "physical_source_degeneracy",
                                passed=bool(rep["pairwise_degenerate"] and all(m % 2 == 0 for m in lead) and rep["schmidt_vs_symplectic_max_deviation"] < 1e-6),
                                computed=float(rep["schmidt_vs_symplectic_max_deviation"]),
                                expected="the symplectic spectrum of a phase-mismatched twin-beam source is pairwise degenerate and its leading squeezing parameters match the Schmidt spectrum of the same source",
                                detail=f"multiplicities {rep['multiplicities'][:4]}, Schmidt-versus-symplectic deviation {rep['schmidt_vs_symplectic_max_deviation']:.1e}"))
    return out



def _iskhakov2012_validator() -> list[ValidationResult]:
    """Stokes witness of a polarization-entangled twin beam: the closed-form
    noise reduction factor, the log-negativity and the brightness
    independence of the witness."""
    from ..bsv_source import brightness_scan, polarization_log_negativity, stokes_entanglement_witness
    dev = max(abs(stokes_entanglement_witness(1e5, e, 1)["nrf"] - (1 - e)) for e in (1.0, 0.8, 0.5, 0.1))
    out = [ValidationResult("iskhakov2012", "stokes_nrf_closed_form", passed=bool(dev < 1e-9), computed=float(dev),
                            expected="noise reduction factor of the Stokes difference equals 1 - eta for ideal twin beams",
                            detail="efficiencies 1.0, 0.8, 0.5, 0.1")]
    w = stokes_entanglement_witness(1e5, 0.8, 1)
    out.append(ValidationResult("iskhakov2012", "classical_reference_is_far_above_one",
                                passed=bool(w["nrf"] < 1 < w["nrf_classical"] and w["nrf_classical"] > 1e3),
                                computed=float(w["nrf_classical"]),
                                expected="two independent beams of the same brightness give a noise reduction factor far above one",
                                detail=f"twin beams {w['nrf']:.3f} against independent beams {w['nrf_classical']:.3g}"))
    e2 = [polarization_log_negativity(r) for r in (0.5, 2.0)]
    dev2 = max(abs(x["log_negativity"] - x["log_negativity_lossless_closed_form"]) for x in e2)
    out.append(ValidationResult("iskhakov2012", "log_negativity_closed_form", passed=bool(dev2 < 1e-9), computed=float(dev2),
                                expected="log-negativity of the lossless polarization-entangled beam equals 2r/ln 2",
                                detail=f"r = 0.5 and 2.0: {e2[0]['log_negativity']:.4f}, {e2[1]['log_negativity']:.4f}"))
    sc = brightness_scan((0.5, 2.0, 5.0), eta=0.9)
    out.append(ValidationResult("iskhakov2012", "witness_survives_brightness",
                                passed=bool(np.allclose(sc["nrf"], 0.1, atol=1e-9) and sc["photons"][-1] > 1e3 and np.all(np.diff(sc["photons"]) > 0)),
                                computed=float(sc["photons"][-1]),
                                expected="the noise reduction factor stays at its loss-limited value while the number of entangled photons grows",
                                detail=f"photons {np.round(sc['photons'], 1).tolist()} at a constant NRF of 0.1"))
    return out


def _iskhakov2016_validator() -> list[ValidationResult]:
    """Heralded sub-Poissonian light: the limits of the conditional Fano
    factor and the heralding efficiency implied by the measured value."""
    from scipy.optimize import brentq

    from ..bsv_source import heralded_fano
    ideal = heralded_fano(6.3e5, 1000, 1.0)["fano"]
    none = heralded_fano(6.3e5, 1000, 0.0)["fano"]
    out = [ValidationResult("iskhakov2016", "conditional_fano_limits", passed=bool(ideal < 1e-9 and abs(none - 1) < 1e-9),
                            computed=float(ideal),
                            expected="perfect detection makes the heralded beam noiseless (F = 0) and no herald leaves it unchanged (F = 1)",
                            detail=f"F(eta=1) = {ideal:.2e}, F(eta=0) = {none:.3f}")]
    etas = np.linspace(0.05, 0.99, 25)
    fanos = np.array([heralded_fano(6.3e5, 1000, float(e))["fano"] for e in etas])
    out.append(ValidationResult("iskhakov2016", "fano_bounded_by_loss", passed=bool(np.all(fanos >= 1 - etas - 1e-9) and np.all(np.diff(fanos) < 0)),
                                computed=float(np.min(fanos - (1 - etas))),
                                expected="the conditional Fano factor decreases with efficiency and never falls below the loss bound 1 - eta",
                                detail="25 efficiencies between 0.05 and 0.99"))
    def g(e):
        return heralded_fano(6.3e5, 1000, e)["fano"] - 0.63
    eta_eff = float(brentq(g, 0.02, 0.999))
    eta_nrf = 1.0 - 10 ** (-7.8 / 10)
    out.append(ValidationResult("iskhakov2016", "heralding_efficiency_inference", passed=bool(0.5 < eta_eff < eta_nrf),
                                computed=eta_eff,
                                expected="the measured Fano factor 0.63 implies an effective heralding efficiency below the value implied by the 7.8 dB noise reduction (mode mismatch between herald and signal)",
                                detail=f"eta from F: {eta_eff:.3f}; eta from the noise reduction factor: {eta_nrf:.3f}"))
    return out


def _perez2015_validator() -> list[ValidationResult]:
    """Source geometries: the beamlike arrangement in the one-dimensional
    model (no acceptance gain; the measured flux gain is out of scope), an
    aperture-limited single-mode beam, the pressure dependence of the fibre
    source, and the dispersionless two-crystal identity."""
    from ..bsv_source import (
        aperture_mode_number,
        beamlike_enhancement,
        beamlike_jsa,
        gvd_engineered_spectrum,
        gvd_scan,
        pcf_bandwidth,
    )
    om = np.linspace(-4, 4, 60)
    # in the one-dimensional low-gain model the walk-off term only tilts the phase-matching ridge, so the acceptance
    # does not change; a closed form sqrt(gvm^2 + walk_off^2)/gvm (12-120 here) is not a property of the model, and
    # the measured flux gain is a high-gain transverse effect outside it
    wide = np.linspace(-48.0, 48.0, 720)
    bl = [beamlike_enhancement(wide, 1.0, walk_off=w, gvm=0.5) for w in (6.0, 20.0)]
    narrow = beamlike_enhancement(om, 1.0, walk_off=6.0, gvm=0.5)
    dev = float(max(abs(b["enhancement_grid"] - 1.0) for b in bl))
    out = [ValidationResult("perez2015", "beamlike_brightness_gain",
                            passed=bool(dev < 0.03 and all(b["enhancement"] == 1.0 and not b["flux_gain_in_scope"] for b in bl)
                                        and narrow["enhancement_grid"] > 1.5 and not narrow["window_converged"]),
                            computed=dev,
                            expected="in the one-dimensional low-gain model removing the walk-off term leaves the acceptance at equal pump unchanged (ratio 1 once the window holds the tilted ridge); the measured flux gain is a high-gain transverse effect outside the model",
                            detail=(f"acceptance ratios {bl[0]['enhancement_grid']:.4f}, {bl[1]['enhancement_grid']:.4f} on a window of +-48 at walk-off 6, 20; "
                                    f"{narrow['enhancement_grid']:.3f} on +-4, where the ridge leaves the window"),
                            note="the flux gain of beam-like emission (more than a factor 100 in the record) is not modelled")]
    # a broadband source (phase matching about ten times wider than the pump) behind a hard aperture, in units of
    # the half width at half maximum of its spectrum; the numbers behind the aperture do not depend on the window
    ap = [aperture_mode_number(np.linspace(-32.0, 32.0, 640), 1.0, gvm=0.3, aperture=a) for a in (1.0, 0.5, 0.25)]
    ap16 = aperture_mode_number(np.linspace(-16.0, 16.0, 320), 1.0, gvm=0.3, aperture=0.25)
    window = max(abs(ap16["mode_number"] / ap[-1]["mode_number"] - 1.0), abs(ap16["transmitted"] / ap[-1]["transmitted"] - 1.0),
                 abs(ap16["emission_width"] / ap[-1]["emission_width"] - 1.0))
    out.append(ValidationResult("perez2015", "aperture_gives_a_single_mode_beam",
                                passed=bool(ap[-1]["mode_number"] < 1.1 and ap[0]["mode_number_open"] > 4
                                            and ap[0]["mode_number"] > ap[1]["mode_number"] > ap[2]["mode_number"]
                                            and 0.1 < ap[-1]["transmitted"] < 0.2 and window < 3e-3),
                                computed=float(ap[-1]["mode_number"]),
                                expected="an aperture of a quarter of the emission half-width brings the mode number of a broadband source close to one at the cost of throughput, whatever the frequency window",
                                detail=(f"gvm = 0.3, emission half-width {ap[0]['emission_width']:.2f} pump widths: mode numbers "
                                        f"{[round(a['mode_number'], 2) for a in ap]} and transmitted fractions "
                                        f"{[round(a['transmitted'], 2) for a in ap]} at apertures 1.0, 0.5, 0.25 (open "
                                        f"{ap[0]['mode_number_open']:.2f} on +-32 pump widths, {ap[0]['window_tail']:.1%} of the "
                                        f"emission outside); the window +-16 changes them by {window:.0e}")))
    pb = [pcf_bandwidth(om, pressure_bar=p, pump_width=1.0) for p in (1.0, 10.0, 40.0)]
    out.append(ValidationResult("perez2015", "fibre_phase_matching_tightens_with_pressure",
                                passed=bool(all(x["raman_free"] for x in pb) and pb[-1]["correlation_width"] < pb[0]["correlation_width"] and pb[-1]["mode_number"] < pb[0]["mode_number"]),
                                computed=float(pb[-1]["mode_number"]),
                                expected="the gas-filled fibre's correlation width and mode number decrease as the filling pressure raises the dispersion",
                                detail=f"mode numbers {[round(x['mode_number'], 2) for x in pb]} at 1, 10, 40 bar"))
    F = beamlike_jsa(om, 1.0, gvm=1.0, matched=True)
    z = gvd_engineered_spectrum(F, 0.0)
    sc = gvd_scan(F, (0.0, 0.3, 1.0, 3.0))
    dev = abs(z["mode_number"] - z["mode_number_single_crystal"])
    out.append(ValidationResult("perez2015", "dispersionless_gap_identity_and_reshaping",
                                passed=bool(dev < 1e-9 and sc["mode_number"].max() / sc["mode_number"].min() > 2),
                                computed=float(dev),
                                expected="a dispersionless gap reproduces the single-crystal Schmidt spectrum exactly, and dispersion reshapes it by more than a factor two in mode number",
                                detail=f"mode numbers {np.round(sc['mode_number'], 3).tolist()} at gap dispersions 0, 0.3, 1, 3"))
    return out


def _gorlach2020_validator() -> list[ValidationResult]:
    """Exact Fock-space route: the classical limit and its 1/nbar scaling,
    the product-state identity when the response is field independent, the
    driver-harmonic correlation, and the validity edge of the ensemble
    picture for joint observables."""
    import copy

    from ..media import GasJet
    from ..qhhg import driver_fock_vector, fock_sfa_state, husimi_validity_report, response_derivatives
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    d = response_derivatives(GasJet(0.5), E0, w, (3, 5), n_cycles=4, pts_per_cycle=80)
    g = 1.0 / abs(d["alpha0"][0])
    rows = [fock_sfa_state(d, driver_fock_vector("coherent", n, n_max=int(2.5 * n)), 0, coupling=g) for n in (25.0, 100.0, 400.0)]
    dev = np.array([abs(r["photons"] - 1.0) for r in rows])
    scaling = float(dev[0] / dev[2] / 16.0)
    out = [ValidationResult("gorlach2020", "classical_limit_and_scaling",
                            passed=bool(dev[-1] < 0.02 and np.all(np.diff(dev) < 0) and 0.5 < scaling < 2.0),
                            computed=float(dev[-1]), expected=0.0, uncertainty=0.02,
                            detail=f"deviation from the classical amplitude {np.round(dev, 4).tolist()} at nbar 25, 100, 400 (1/nbar scaling {scaling:.2f})")]
    d0 = copy.deepcopy(d)
    d0["d1"] = np.zeros_like(d["d1"])
    d0["d2"] = np.zeros_like(d["d2"])
    s0 = fock_sfa_state(d0, driver_fock_vector("coherent", 25.0, n_max=80), 0, coupling=g)
    out.append(ValidationResult("gorlach2020", "product_state_identity",
                                passed=bool(abs(s0["mutual_information_bits"]) < 1e-9 and abs(s0["mandel_q"]) < 1e-6
                                            and abs(s0["photons"] - 1.0) < 1e-9),
                                computed=float(abs(s0["mutual_information_bits"])), expected=0.0,
                                detail="a field-independent harmonic response leaves the driver and the harmonic in a product state with a coherent harmonic"))
    mi = [r["mutual_information_bits"] for r in rows]
    out.append(ValidationResult("gorlach2020", "driver_harmonic_correlation", passed=bool(mi[0] > mi[-1] > 0),
                                computed=float(mi[0]),
                                expected="the driving mode and the harmonic are correlated, and the correlation falls as the driver is made brighter",
                                detail=f"mutual information {np.round(mi, 4).tolist()} bits at nbar 25, 100, 400"))
    rep = husimi_validity_report(d, driver_fock_vector("coherent", 25.0, n_max=140), 0, coupling=g, n_samples=20000)
    e = rep["ensembles"]
    mi25 = {k: e[k]["mutual_information_bits"] / rep["mutual_information_exact"] for k in e}
    ok = (abs(e["wigner"]["traced_deviation"]) < 1e-3 and abs(e["wigner"]["mandel_deviation"]) < 1e-2
          and e["wigner"]["joint_disagreement"] < 0.05 and abs(mi25["wigner"] - 1.0) < 0.05
          and 0.12 < e["husimi"]["traced_deviation"] < 0.20 and e["husimi"]["joint_disagreement"] > 0.12
          and -0.20 < e["p"]["traced_deviation"] < -0.12 and e["p"]["joint_disagreement"] > 0.12
          and rep["truncation_residual"] < 1e-8)
    out.append(ValidationResult("gorlach2020", "husimi_validity_edge", passed=bool(ok),
                                computed=float(e["husimi"]["joint_disagreement"]),
                                expected="the ensemble picture depends on the ordering of its samples: Wigner samples with the ordered photon number "
                                         "reproduce the traced harmonic numbers and the joint driver-harmonic distribution, Husimi and P samples "
                                         "neither",
                                detail=f"nbar = 25: traced photon number {100 * e['wigner']['traced_deviation']:+.2f} % (Wigner), "
                                       f"{100 * e['husimi']['traced_deviation']:+.1f} % (Husimi), {100 * e['p']['traced_deviation']:+.1f} % (P); joint "
                                       f"total-variation distance {e['wigner']['joint_disagreement']:.3f}, {e['husimi']['joint_disagreement']:.3f}, "
                                       f"{e['p']['joint_disagreement']:.3f}; mutual information {mi25['wigner']:.2f}, {mi25['husimi']:.2f}, "
                                       f"{mi25['p']:.2f} of the exact one"))
    rep = [husimi_validity_report(d, driver_fock_vector("coherent", nb, n_max=int(nb + 12 * np.sqrt(nb) + 20)), 0, coupling=g,
                                  n_samples=20000) for nb in (100.0, 400.0, 900.0)]
    corr = [(r["photons_exact"] - 1) * r["nbar"] for r in rep]
    hus = [r["ensembles"]["husimi"]["traced_deviation"] * r["nbar"] for r in rep]
    pfn = [-r["ensembles"]["p"]["traced_deviation"] * r["nbar"] for r in rep]
    wig = [abs(r["ensembles"]["wigner"]["traced_deviation"]) for r in rep]
    mi_w = [r["ensembles"]["wigner"]["mutual_information_bits"] / r["mutual_information_exact"] for r in rep]
    mi_h = [r["ensembles"]["husimi"]["mutual_information_bits"] / r["mutual_information_exact"] for r in rep]
    tv_w = [r["ensembles"]["wigner"]["joint_disagreement"] for r in rep]
    ok = (max(corr) / min(corr) < 1.1 and max(hus) / min(hus) < 1.1 and max(pfn) / min(pfn) < 1.1 and max(wig) < 1e-3
          and all(abs(x - 1.0) < 0.02 for x in mi_w) and all(1.8 < x < 2.1 for x in mi_h)
          and tv_w[0] > tv_w[1] > tv_w[2] and tv_w[2] < 0.01)
    out.append(ValidationResult("gorlach2020", "ensemble_reproduces_traced_numbers_not_correlations", passed=bool(ok),
                                computed=float(mi_h[-1]),
                                expected="traced numbers exact under Wigner sampling and off by +-c/nbar under Husimi and P sampling; the "
                                         "driver-harmonic mutual information reproduced by the Wigner samples, doubled by the Husimi samples and "
                                         "absent for the P function",
                                detail=f"exact harmonic photon number 1 + {np.mean(corr):.1f}/nbar; Husimi {np.mean(hus):+.1f}/nbar and P "
                                       f"{-np.mean(pfn):+.1f}/nbar relative to it; mutual information over the exact one {np.round(mi_w, 3).tolist()} "
                                       f"(Wigner) and {np.round(mi_h, 2).tolist()} (Husimi), Wigner joint distance {np.round(tv_w, 4).tolist()}, at "
                                       "nbar 100, 400, 900"))
    return out


def _gorlach2023_validator() -> list[ValidationResult]:
    """The harmonic yield follows the driver's amplitude-quadrature
    variance, which is the mechanism by which non-coherent drivers exceed
    the coherent-state yield."""
    from ..media import GasJet
    from ..qhhg import driver_fock_vector, fock_sfa_state, response_derivatives
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    d = response_derivatives(GasJet(0.5), E0, w, (3, 5), n_cycles=4, pts_per_cycle=80)
    g = 1.0 / abs(d["alpha0"][0])
    var, ph = [], []
    for r in (0.6, 0.0, -0.6):
        st = driver_fock_vector("squeezed_coherent", 25.0, n_max=140, squeezing=r) if r else driver_fock_vector("coherent", 25.0, n_max=140)
        s = fock_sfa_state(d, st, 0, coupling=g)
        var.append(s["quadrature_variance"])
        ph.append(s["photons"])
    ok = bool(np.all(np.diff(var) > 0) and np.all(np.diff(ph) > 0))
    return [ValidationResult("gorlach2023", "yield_tracks_quadrature_variance", passed=ok, computed=float(ph[-1] / ph[0]),
                             expected="the harmonic photon number increases monotonically with the amplitude-quadrature variance of the driver",
                             detail=f"quadrature variance {np.round(var, 5).tolist()} gives photon numbers {np.round(ph, 4).tolist()}")]


def _stammer2026_antibunching_validator() -> list[ValidationResult]:
    """Closed forms of the anti-bunching witness and the emitter-number
    dilution that makes it a few-emitter observable."""
    import math

    from ..hhg_click_statistics import (
        antibunching_witness,
        diluted_g2,
        emitter_number_crossover,
        fock_reference,
        shots_to_certify_antibunching,
    )
    dev = []
    for n in (1, 2, 5):
        pn = np.zeros(n + 1)
        pn[n] = 1.0
        w = antibunching_witness(pn, shots=10**6)
        dev.append(abs(w["g2"] - fock_reference(n)["g2"]))
        dev.append(abs(w["mandel_q"] + 1.0))
    k = np.arange(60)
    lam = 4.0
    coh = np.exp(-lam) * lam**k / np.array([math.factorial(i) for i in k])
    th = (lam / (1 + lam)) ** k / (1 + lam)
    dev.append(abs(antibunching_witness(coh, shots=10**6)["g2"] - 1.0))
    dev.append(abs(antibunching_witness(th, shots=10**6)["g2"] - 2.0))
    out = [ValidationResult("stammer2026_antibunching", "witness_closed_forms", passed=bool(max(dev) < 5e-4),
                            computed=float(max(dev)), expected=0.0, uncertainty=5e-4,
                            detail="Fock states give g2 = 1 - 1/n and Q = -1; coherent gives g2 = 1 and thermal g2 = 2")]
    pn = np.zeros(6)
    pn[5] = 1.0
    raw = {k: 5.0**k for k in (1, 2, 3, 4)}                      # the raw moments of the same Fock state
    g2s = [antibunching_witness(pn, shots=10**6, eta=e)["g2"] for e in (1.0, 0.5, 0.2)]
    g2s += [antibunching_witness(moments=raw, shots=10**6, eta=e)["g2"] for e in (1.0, 0.5, 0.2)]
    qs = [antibunching_witness(pn, shots=10**6, eta=e)["mandel_q"] for e in (1.0, 0.5, 0.2)]
    qs += [antibunching_witness(moments=raw, shots=10**6, eta=e)["mandel_q"] for e in (1.0, 0.5, 0.2)]
    dq = max(abs(q + e) for q, e in zip(qs, (1.0, 0.5, 0.2, 1.0, 0.5, 0.2)))
    out.append(ValidationResult("stammer2026_antibunching", "loss_invariance_of_g2",
                                passed=bool(float(np.ptp(g2s)) < 1e-12 and dq < 1e-9), computed=float(np.ptp(g2s)), expected=0.0,
                                detail=f"g2 unchanged at {g2s[0]:.3f} while the Mandel factor scales as -eta, by thinning the "
                                       "distribution and by scaling the factorial moments"))
    d = diluted_g2(0.5, (1, 2, 10, 100))
    law = float(np.max(np.abs((1.0 - d["g2"]) * d["n_emitters"] - 0.5)))
    scal = float(np.max(np.abs(d["shots_relative"] - d["n_emitters"] ** 2)))
    out.append(ValidationResult("stammer2026_antibunching", "dilution_and_shot_scaling",
                                passed=bool(law < 1e-12 and scal < 1e-9), computed=2.0, expected=2.0,
                                detail="depth falls as 1/N and the shots needed grow as N squared"))
    c1 = emitter_number_crossover(0.5, shots=10**4, mean_photons=1.0)
    c2 = emitter_number_crossover(0.5, shots=10**6, mean_photons=1.0)
    budget = shots_to_certify_antibunching(0.5, mean_photons=1.0, typed=False)
    m = budget["shots"]
    out.append(ValidationResult("stammer2026_antibunching", "antibunching_is_a_few_emitter_observable",
                                passed=bool(c1["n_star"] < c2["n_star"] and abs(c2["n_star"] / c1["n_star"] - 10.0) < 1e-6 and m > 1),
                                computed=float(c1["n_star"]),
                                expected="the certifiable emitter number grows only as the square root of the shots",
                                detail=f"N* = {c1['n_star']:.1f} at 1e4 shots and {c2['n_star']:.1f} at 1e6; {m:.0f} shots put a single emitter's "
                                       f"g2 = 0.5 two standard errors below one at one detected photon per shot (asymptotic: "
                                       f"{budget['two_photon_events']:.1f} two-photon events expected)"))
    return out


def _lange2025hierarchy_validator() -> list[ValidationResult]:
    """Completeness of the route decision table and the closed form of the
    Markov photonic state."""
    from ..qhhg import decision_table, markov_scan, markov_state_photonic, route_recommendation
    dt = decision_table(nbar=25.0, relative_fluctuation=0.05, n_max=200)
    joint = route_recommendation("joint_driver_harmonic", nbar=25.0)
    bsv = route_recommendation("traced_spectrum", nbar=1e6, mean_field=False)
    ok = bool(dt["complete"] and joint["recommended"] == "fock_exact" and joint["applicable"] == ["fock_exact"]
              and bsv["recommended"] == "ensemble")
    out = [ValidationResult("lange2025hierarchy", "decision_table_is_complete", passed=ok, computed=float(len(dt["rows"])),
                            expected="every observable receives a route; the joint distribution admits only the exact route and a zero-mean driver falls back to the ensemble",
                            detail=f"recommendations {[(r['observable'], r['recommended']) for r in dt['rows']]}")]
    dev = []
    for tau in (0.01, 0.1, 1.0, 5.0):
        m = markov_state_photonic(correlation_time=tau, omega=1.0)
        dev.append(abs(m["ratio"] - 1.0 / (1.0 + tau**2)))
        dev.append(abs(m["photons_full"] / m["photons_markov"] - m["ratio"]) if m["photons_markov"] > 0 else 0.0)
    out.append(ValidationResult("lange2025hierarchy", "markov_closed_form", passed=bool(max(dev) < 1e-12),
                                computed=float(max(dev)), expected=0.0,
                                detail="the Markov and non-Markovian photon numbers differ by 1/(1 + (omega tau)^2) for an exponentially correlated current"))
    sc = markov_scan((0.01, 0.1, 1.0, 5.0), omega=1.0)
    short = markov_state_photonic(correlation_time=1e-6, omega=1.0)
    out.append(ValidationResult("lange2025hierarchy", "markov_validity_edge",
                                passed=bool(sc["monotonic"] and short["markov_valid"] and abs(short["ratio"] - 1.0) < 1e-9
                                            and not markov_state_photonic(correlation_time=1.0, omega=1.0)["markov_valid"]),
                                computed=float(sc["ratio"][-1]),
                                expected="the Markov state is exact in the short-memory limit and is flagged once the memory time reaches the inverse emitted frequency",
                                detail=f"ratios {np.round(sc['ratio'], 4).tolist()} at memory times 0.01, 0.1, 1 and 5"))
    return out


def _riveradean2025mtef_validator() -> list[ValidationResult]:
    """Every route applicable to a bright coherent driver, run on one
    problem and referred to the exact one."""
    from ..media import GasJet
    from ..qhhg import hierarchy_report
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    h = hierarchy_report(GasJet(0.5), w, (3, 5), E0, nbar=100.0, n_max=260, n_samples=24)
    worst = max(h["deviation_from_exact"].values())
    return [ValidationResult("riveradean2025mtef", "routes_agree_where_applicable",
                             passed=bool(h["consistent"] and worst < 0.3 and len(h["photons"]) == 3),
                             computed=float(worst),
                             expected="the routes that apply to a bright coherent driver agree on the traced photon number inside their documented tolerances",
                             detail=f"deviations from the exact route {({k: round(v, 4) for k, v in h['deviation_from_exact'].items()})} at nbar = 100")]


def _cutoff_fluctuations2026_validator() -> list[ValidationResult]:
    """Fano closed forms, the coherent reference and the sub-shot-noise
    witness, the ponderomotive bound on the cutoff slope, and the range over
    which the knee transduces the intensity linearly."""
    from ..drivers import AmplitudeSqueezedDriver, BSVDriver, CoherentDriver, ThermalDriver
    from ..media import GasJet
    from ..qhhg import cutoff_slope, cutoff_variance, driver_fano, fano_reference, sub_sql_witness
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    n = 1e3
    sh2 = float(np.sinh(0.8) ** 2)
    f_sq = float(np.exp(-1.6) * (1.0 - sh2 / n) + 2.0 * sh2 * (1.0 + sh2) / n)      # D(alpha) S(r)|0> with n photons in all
    dev = [abs(driver_fano(CoherentDriver(), n)["fano"] - 1.0),
           abs(driver_fano(ThermalDriver(), n)["fano"] - (1.0 + n)),
           abs(driver_fano(BSVDriver(4), n)["fano"] - (2.0 + 2 * n / 4)),
           abs(driver_fano(AmplitudeSqueezedDriver(0.8), n)["fano"] - f_sq),
           abs(driver_fano(AmplitudeSqueezedDriver(0.8), 1e12)["fano"] - np.exp(-1.6)),
           abs(fano_reference("bsv", n, 4)["ratio"] - (2.0 + 2 * n / 4))]
    out = [ValidationResult("cutoff_fluctuations2026", "fano_closed_forms", passed=bool(max(dev) < 1e-9),
                            computed=float(max(dev)), expected=0.0,
                            detail="coherent 1, thermal 1 + nbar, M-mode BSV 2 + 2 nbar/M, amplitude squeezed "
                                   "exp(-2r) (1 - sinh^2 r/nbar) + 2 sinh^2 r cosh^2 r/nbar, exp(-2r) for a bright driver")]
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    sl = cutoff_slope(GasJet(0.5), E0, w, n_cycles=6, pts_per_cycle=120)
    lo = cutoff_slope(GasJet(0.5), intensity_wcm2_to_E0_au(3.0e13), w, n_cycles=6, pts_per_cycle=120)
    out.append(ValidationResult("cutoff_fluctuations2026", "ponderomotive_bound_on_the_slope",
                                passed=bool(sl["within_bound"] and lo["within_bound"] and sl["depletion_factor"] < 1.0),
                                computed=float(sl["depletion_factor"]),
                                expected="the measured cutoff slope stays below the ponderomotive law 3.17 U_p / hbar omega, which depletion pulls it away from",
                                detail=(f"slope {sl['slope_orders_per_relative_intensity']:.2f} +- {sl['slope_stderr']:.2f} against a bound of "
                                        f"{sl['ponderomotive_bound']:.2f} at 1e14 W/cm^2 (least squares over +-20 % in five points; "
                                        f"{lo['depletion_factor']:.2f} of the bound at 3e13 W/cm^2)")))
    s_val = sl["slope_orders_per_relative_intensity"]
    coh = sub_sql_witness(CoherentDriver(), GasJet(0.5), E0, w, n_photons=n, n_samples=8, slope=s_val, n_cycles=6, pts_per_cycle=120)
    sq = sub_sql_witness(AmplitudeSqueezedDriver(0.8), GasJet(0.5), E0, w, n_photons=n, n_samples=8, slope=s_val, n_cycles=6, pts_per_cycle=120)
    # a thermal driver spans many knee steps: its ratio is measured on the sampled cutoffs and must follow its Fano
    # factor through the medium, up to the quadrature error of the eight nodes on the thermal law's variance (0.71)
    thw = sub_sql_witness(ThermalDriver(), GasJet(0.5), E0, w, n_photons=n, n_samples=8, n_cycles=6, pts_per_cycle=120)
    unresolved = all(x["ratio_source"].endswith("(input)") and x["significance"] is None and x["stderr"] is None for x in (coh, sq))
    measured = bool(thw["ratio_source"] == "sampled cutoffs" and 0.6 < thw["ratio"] / thw["fano_input"] < 0.85)
    out.append(ValidationResult("cutoff_fluctuations2026", "coherent_reference_and_sub_sql_witness",
                                passed=bool(abs(coh["ratio"] - 1.0) < 1e-9 and not coh["sub_sql"]
                                            and abs(sq["ratio"] - f_sq) < 1e-9 and sq["sub_sql"] and sq["p_function_negative"]
                                            and unresolved and measured),
                                computed=float(sq["ratio"]), expected=f_sq,
                                detail="a coherent and an amplitude-squeezed driver of 1e3 photons lie below one knee step: the witness returns "
                                       "their Fano factors as inputs (1 and exp(-2r) (1 - sinh^2 r/nbar) + 2 sinh^2 r cosh^2 r/nbar), without a "
                                       f"significance; a thermal driver is measured on the sampled cutoffs at {thw['ratio'] / thw['fano_input']:.2f} "
                                       "of its Fano factor (eight stratified nodes)"))
    # each driver takes the cutoff slope over its own intensity range (slope=None); the knee is a staircase in the
    # intensity, so a driver narrower than one knee step cannot be judged by it
    kv = dict(n_photons=n, n_samples=8, n_cycles=6, pts_per_cycle=120)
    th = cutoff_variance(ThermalDriver(), GasJet(0.5), E0, w, **kv)
    mid = cutoff_variance(BSVDriver(200), GasJet(0.5), E0, w, **kv)
    narrow = cutoff_variance(BSVDriver(5000), GasJet(0.5), E0, w, **kv)
    cohv = cutoff_variance(CoherentDriver(), GasJet(0.5), E0, w, **kv)
    resolved_ok = all(c["knee_resolved"] and c["linear_response_valid"] for c in (th, mid))
    unresolved_ok = all(not c["knee_resolved"] and not c["linear_response_valid"] for c in (narrow, cohv))
    out.append(ValidationResult("cutoff_fluctuations2026", "linear_transduction_holds_above_one_knee_step",
                                passed=bool(resolved_ok and unresolved_ok),
                                computed=float(th["linearity_ratio"]),
                                expected=("the cutoff transduces the intensity linearly for every driver that spans several knee steps, "
                                          "a thermal driver included, and the knee cannot resolve a driver narrower than one knee step"),
                                detail=(f"linearity ratio {th['linearity_ratio']:.3f} for a thermal driver and {mid['linearity_ratio']:.3f} "
                                        f"for BSV with M = 200, each with the slope over its own range; BSV with M = 5000 and a "
                                        f"coherent driver of {n:g} photons spread less than one knee step "
                                        f"({th['knee_step']:.3f} in relative intensity) and are reported unresolved")))
    return out


def _lange2024correlation_validator() -> list[ValidationResult]:
    """The uncorrelated closed-shell limit emits an exactly coherent state;
    interaction switches the connected correlation on."""
    from ..theory import HubbardHHG, closed_shell, hubbard_current_correlation, hubbard_quantum_state
    w, E0 = 0.005, 0.008
    kw = dict(n_cycles=3.0, omega_max=5 * w)          # grid sized to resolve the highest frequency evaluated
    free = HubbardHHG(L=6, t0=0.026, U=0.0)
    c0 = hubbard_current_correlation(free, E0, w, **kw)
    og = np.array([2 * w, 3 * w, 5 * w])
    s0 = hubbard_quantum_state(free, E0, w, og, coupling=1e-3, corr=c0)
    ok = bool(c0["max_abs_C"] < 1e-9 and np.max(s0["n"]) < 1e-10
              and np.max(np.abs(s0["min_variance"] - 0.5)) < 1e-10)
    out = [ValidationResult("lange2024correlation", "uncorrelated_limit_is_exactly_coherent", passed=ok,
                            computed=float(c0["max_abs_C"]), expected=0.0, uncertainty=1e-9,
                            detail=f"L = 6 closed shell at U = 0: max|C| = {c0['max_abs_C']:.1e}, fluctuation photons {np.max(s0['n']):.1e}, minimum variance exactly the vacuum")]
    out.append(ValidationResult("lange2024correlation", "correlation_is_hermitian", passed=bool(c0["hermiticity_residual"] < 1e-12),
                                computed=float(c0["hermiticity_residual"]), expected=0.0,
                                detail="C(t,t') = C(t',t)* by construction of the ordered product"))
    shells = {L: closed_shell(L) for L in (2, 4, 6, 8, 10)}
    open_model = HubbardHHG(L=4, t0=0.026, U=0.0)
    open_shell = hubbard_current_correlation(open_model, E0, w, **kw)
    manifold, closed = open_model.ground_manifold(), HubbardHHG(L=2, t0=0.026, U=0.0).ground_manifold()
    unit = open_model.t0 * open_model.a
    spread = float(manifold["current"][-1] - manifold["current"][0]) / unit
    out.append(ValidationResult("lange2024correlation", "closed_shell_condition", passed=bool(
        shells == {2: True, 4: False, 6: True, 8: False, 10: True} and closed["dimension"] == 1 and manifold["dimension"] == 6
        and abs(spread - 8.0) < 1e-9 and open_shell["max_abs_C"] > 1e-3),
        computed=spread,
        expected="the coherent-state limit needs a closed shell (L = 2, 6, 10): there the ground state is single; on the open "
                 "shell L = 4 at U = 0 six ground states are degenerate and the current takes the values 0 and +-4 t0 a among "
                 "them (a spread of 8 t0 a), so a ground state that mixes them has a connected correlation",
        detail=f"L = 2: {closed['dimension']} ground state; L = 4: {manifold['dimension']} ground states, the current spans "
               f"{spread:.9f} t0 a among them, and the ground state that the sparse eigensolver returns has max|C| above 1e-3 "
               "(0.06 on one processor and 0.4 on another: which state of the manifold it returns depends on its round-off)"))
    n_of_u = []
    for U in (0.0, 0.13, 0.26):
        m = HubbardHHG(L=6, t0=0.026, U=U)
        st = hubbard_quantum_state(m, E0, w, np.array([2 * w]), coupling=1e-3, **kw)
        n_of_u.append(float(st["n"][0]))
    out.append(ValidationResult("lange2024correlation", "interaction_switches_on_fluctuations",
                                passed=bool(n_of_u[0] < 1e-10 and min(n_of_u[1], n_of_u[2]) > 1e-3),
                                computed=float(n_of_u[-1]),
                                expected="the fluctuation photon number is zero without interaction and finite with it",
                                detail=f"fluctuation photons {np.round(n_of_u, 6).tolist()} at U = 0, 0.13, 0.26"))
    return out


def _lange2025exciton_validator() -> list[ValidationResult]:
    """The V = 0 regression identity, the binding of the exciton by the
    nearest-neighbour interaction, and the squeezing it produces."""
    from ..theory import HubbardHHG, exciton_energy, hubbard_current_correlation, hubbard_quantum_state
    a = HubbardHHG(L=4, t0=0.026, U=0.26)
    b = HubbardHHG(L=4, t0=0.026, U=0.26, V=0.0)
    dev = float(np.max(np.abs((a._hamiltonian(0.03) - b._hamiltonian(0.03)).toarray())))
    out = [ValidationResult("lange2025exciton", "zero_interaction_regression", passed=bool(dev < 1e-14),
                            computed=dev, expected=0.0,
                            detail="V = 0 reproduces the plain Hubbard Hamiltonian element by element")]
    w, E0 = 0.005, 0.008
    Vs = (0.0, 0.05, 0.10)
    exc = [exciton_energy(HubbardHHG(L=4, t0=0.026, U=0.26, V=V))["exciton_energy"] for V in Vs]
    out.append(ValidationResult("lange2025exciton", "exciton_binds_with_interaction",
                                passed=bool(np.all(np.diff(exc) < 0) and exc[-1] < 0.26),
                                computed=float(0.26 - exc[-1]),
                                expected="the brightest optical excitation moves below the upper Hubbard band as the nearest-neighbour interaction binds the doublon-holon pair",
                                detail=f"excitation energies {np.round(exc, 5).tolist()} at V = 0, 0.05, 0.10 with U = 0.26"))
    og = np.linspace(2 * w, 60 * w, 233)
    peaks, mins, at_exciton, nyq = [], [], [], None
    for V, ex_V in zip(Vs, exc):
        m = HubbardHHG(L=4, t0=0.026, U=0.26, V=V)
        c = hubbard_current_correlation(m, E0, w, n_cycles=3.0, omega_max=float(og.max()))
        st = hubbard_quantum_state(m, E0, w, og, coupling=1e-3, corr=c)
        nyq = float(c["nyquist_harmonic"])
        i = int(np.argmin(st["min_variance"]))
        peaks.append(float(og[i] / w))
        mins.append(float(st["min_variance"][i]))
        at_exciton.append(float(np.interp(ex_V, og, st["min_variance"])))
    res = w / 3.0                                          # frequency resolution of the three-cycle pulse
    at_line = abs(peaks[1] * w - exc[1]) <= 3 * res       # V = 0.05: the minimum sits at the exciton line
    switched_on = mins[1] < mins[0] - 0.005 and mins[2] < mins[0] - 0.005 and mins[0] > 0.49
    out.append(ValidationResult("lange2025exciton", "interaction_switches_on_squeezing_at_the_exciton",
                                passed=bool(switched_on and at_line),
                                computed=float(mins[1]),
                                expected=("without the nearest-neighbour interaction the light stays within 1% of the vacuum variance; "
                                          "binding the exciton switches squeezing on, with the minimum at the exciton line for V = 0.05 "
                                          "(within three resolution units) and between exciton and upper Hubbard band for V = 0.10"),
                                detail=(f"minimum variance {np.round(mins, 4).tolist()} at {np.round(peaks, 1).tolist()} drive frequencies, "
                                        f"exciton energies {np.round(np.array(exc) / w, 1).tolist()}, variance at the exciton "
                                        f"{np.round(at_exciton, 4).tolist()}, for V = 0, 0.05, 0.10; correlation grid resolves "
                                        f"frequencies to 0.8 x Nyquist = {0.8 * nyq:.1f} drive frequencies")))
    # sampling identity: a retained grid with Nyquist frequency w_N aliases with period 2 w_N, and the guard rejects it
    m = HubbardHHG(L=4, t0=0.026, U=0.26, V=0.10)
    c_alias = hubbard_current_correlation(m, E0, w, n_cycles=3.0, pts_per_cycle=12, stride=2)
    wN = c_alias["nyquist_omega"]
    st_alias = hubbard_quantum_state(m, E0, w, np.array([1.1 * w, 1.1 * w + 2 * wN]), coupling=1e-3, corr=c_alias, allow_aliased=True)
    dev = float(abs(st_alias["min_variance"][0] - st_alias["min_variance"][1]))
    try:
        hubbard_quantum_state(m, E0, w, og, coupling=1e-3, corr=c_alias)
        guarded = False
    except ValueError:
        guarded = True
    out.append(ValidationResult("lange2025exciton", "nyquist_alias_identity_and_guard", passed=bool(dev < 1e-10 and guarded),
                                computed=dev, expected=0.0, uncertainty=1e-10,
                                detail=(f"with 18 retained times over three cycles the Nyquist frequency is {wN / w:.4f} drive frequencies; "
                                        f"the variance at 1.1 and 1.1 + 2 x {wN / w:.4f} agree to {dev:.1e}, and frequencies above 0.8 x Nyquist are rejected")))
    # the Mott chain as a second-order emission source, and its free-band limit
    from ..theory.hubbard_hhg import HubbardHHG as _HH
    from ..theory.mott_source import free_band_current, kernel_strength, mott_source
    t0_, E0_, om_ = 0.026, 0.008, 0.0075
    kw_ = dict(n_cycles=2.0, pts_per_cycle=12)
    s_free = mott_source(_HH(L=6, t0=t0_, U=0.0), E0_, om_, [1, 3, 5], **kw_)
    fb = free_band_current(_HH(L=6, t0=t0_, U=0.0), E0_, om_, times=s_free.t, **kw_)
    dev_ = float(np.max(np.abs(s_free.d_mean - fb["current"])) / np.max(np.abs(fb["current"])))
    out.append(ValidationResult("lange2025exciton", "free_limit_matches_the_bloch_band_source", passed=bool(dev_ < 1e-10),
                                computed=dev_, expected=0.0,
                                detail=f"exact many-body current of the U = 0 chain against the sum over its {fb['n_electrons']} occupied Bloch orbitals"))
    k_free = kernel_strength(s_free)
    out.append(ValidationResult("lange2025exciton", "free_limit_has_no_connected_current_fluctuations", passed=bool(k_free < 1e-10),
                                computed=k_free, expected=0.0,
                                detail="a band of Bloch electrons keeps its crystal momenta, so the current operator is diagonal and its connected kernel vanishes"))
    ks_ = [kernel_strength(mott_source(_HH(L=6, t0=t0_, U=u_), E0_, om_, [1, 3, 5], **kw_)) for u_ in (0.5 * t0_, 4 * t0_, 10 * t0_)]
    out.append(ValidationResult("lange2025exciton", "interaction_turns_on_the_kernel", passed=bool(min(ks_) > 1e8 * max(k_free, 1e-300)),
                                computed=float(min(ks_)), expected="far above the free-limit kernel",
                                detail=f"kernel strengths {ks_[0]:.2f}, {ks_[1]:.2f}, {ks_[2]:.2f} at U/4t0 = 0.12, 1, 2.5 against {k_free:.1e} at U = 0"))
    cap_ = s_free.capability()
    ok_order = s_free.order == 2 and "source:2" in cap_.provides
    try:
        s_free.cumulants(3)
        ok_order = False
    except Exception:
        pass
    out.append(ValidationResult("lange2025exciton", "mott_chain_is_an_order_two_source", passed=bool(ok_order), computed=2.0,
                                expected="order 2, cumulants(3) refused",
                                detail="the exact connected current correlation enters the source protocol without Wick factorization"))
    return out


def _bicircular_leakage2026_validator() -> list[ValidationResult]:
    """Forbidden-line intensity is linear in the asymmetry variance and the
    classical limit is dark."""
    from ..chiral_qhhg import bicircular_quantum_lines
    dark = bicircular_quantum_lines(q_max=16, asym_variance=0.0)
    forb = np.asarray(dark["intensity"])[np.asarray(dark["forbidden_line"])]
    out = [ValidationResult("bicircular_leakage2026", "classical_limit_is_dark",
                            passed=bool(forb.size > 0 and float(np.max(np.abs(forb))) < 1e-15),
                            computed=float(np.max(np.abs(forb))), expected=0.0,
                            detail="with no asymmetry fluctuation the 3n lines vanish identically")]
    vs = np.array([0.01, 0.02, 0.04])
    tot = []
    for v in vs:
        d = bicircular_quantum_lines(q_max=16, asym_variance=float(v))
        tot.append(float(np.sum(np.asarray(d["intensity"])[np.asarray(d["forbidden_line"])])))
    ratios = np.array(tot) / vs
    out.append(ValidationResult("bicircular_leakage2026", "forbidden_intensity_linear_in_variance",
                                passed=bool(float(np.max(np.abs(ratios / ratios[0] - 1.0))) < 1e-9),
                                computed=float(np.max(np.abs(ratios / ratios[0] - 1.0))), expected=0.0,
                                detail=f"total forbidden intensity {np.round(tot, 6).tolist()} at variances {vs.tolist()}"))
    return out


def _topology_statistics2026_validator() -> list[ValidationResult]:
    """Closed forms of the field-counting estimator and the topological
    invariant carried with it.  No robustness claim is registered."""
    from ..hhg_click_statistics import gaussian_counting_statistics, topological_photon_statistics
    from ..media import SSHChain
    from ..qed import gaussian_state_from_moments
    dev = [abs(gaussian_counting_statistics(gaussian_state_from_moments(2.0 + 0j, 0.0, 0.0))["g2"] - 1.0)]
    for nb in (0.5, 2.0, 8.0):
        t = gaussian_counting_statistics(gaussian_state_from_moments(0.0, nb, 0.0))
        dev += [abs(t["g2"] - 2.0), abs(t["mandel_q"] - nb)]
    for r in (0.4, 0.8):
        n = float(np.sinh(r) ** 2)
        m = float(np.sinh(r) * np.cosh(r))
        sq = gaussian_counting_statistics(gaussian_state_from_moments(0.0, n, m))
        dev.append(abs(sq["g2"] - (3.0 + 1.0 / n)))
    out = [ValidationResult("topology_statistics2026", "counting_estimator_closed_forms", passed=bool(max(dev) < 1e-6),
                            computed=float(max(dev)), expected=0.0, uncertainty=1e-6,
                            detail="coherent gives 1, thermal 2 with Q = nbar at three brightnesses, squeezed vacuum 3 + 1/nbar")]
    grid = np.linspace(0.01, 0.3, 60)
    kwargs = dict(coupling=1e-3, n_cycles=6, pts_per_cycle=80, gauge="length")
    topo = topological_photon_statistics(SSHChain(n_cells=6, v=0.06, w=0.10), 0.002, 0.02, grid, **kwargs)
    triv = topological_photon_statistics(SSHChain(n_cells=6, v=0.10, w=0.06), 0.002, 0.02, grid, **kwargs)
    ok = bool(topo["winding_number"] == 1 and triv["winding_number"] == 0 and topo["topological"] and not triv["topological"]
              and abs(abs(topo["zak_phase"]) - np.pi) < 1e-9 and abs(triv["zak_phase"]) < 1e-9)
    out.append(ValidationResult("topology_statistics2026", "invariant_matches_the_closed_form", passed=ok,
                                computed=float(topo["winding_number"]), expected=1.0,
                                detail="the counting readout carries the winding number and Zak phase the chain reports in closed form"))
    # a dim mode with squeezing character has g2 = 3 + 1/nbar, which diverges as it darkens;
    # the near-gap modes of these chains sit far below one photon, so a contrast built from
    # them is dominated by brightness rather than by topology
    n_dim = float(topo["photons_near_gap"])
    dim = gaussian_counting_statistics(gaussian_state_from_moments(
        0.0, n_dim, float(np.sqrt(n_dim * (n_dim + 1.0)))))
    out.append(ValidationResult("topology_statistics2026", "dark_mode_divergence_is_visible",
                                passed=bool(n_dim < 1e-4 and dim["g2"] > 1e3
                                            and abs(dim["g2"] - (3.0 + 1.0 / n_dim)) / dim["g2"] < 1e-6),
                                computed=float(dim["g2"]),
                                expected="a dim squeezed mode has g2 = 3 + 1/nbar, so the estimator diverges as the mode darkens and the near-gap modes here are far below one photon",
                                detail=f"brightest near-gap mode carries {n_dim:.1e} photons, for which a squeezed mode would give g2 = {dim['g2']:.1e}"))
    return out


def _cavity_ull_validator() -> list[ValidationResult]:
    """Cavity route: the free-space identity, the no-fluctuation limit and
    the trade the output coupling makes."""
    from ..theory import (
        HubbardHHG,
        cavity_purcell_scan,
        cavity_ull_state,
        hubbard_current_correlation,
        hubbard_quantum_state,
    )
    w, E0 = 0.005, 0.008
    m = HubbardHHG(L=4, t0=0.026, U=0.26)
    Om = 5 * w
    c = hubbard_current_correlation(m, E0, w, n_cycles=3.0, omega_max=Om)      # grid resolves Omega
    free = hubbard_quantum_state(m, E0, w, np.array([Om]), coupling=1e-3, corr=c)
    cav = cavity_ull_state(c, Om, kappa=0.0, coupling=1e-3)
    dev = float(max(abs(free["n"][0] - cav["n"]), abs(free["min_variance"][0] - cav["min_variance"])))
    out = [ValidationResult("topology_statistics2026_cavity", "cavity_reduces_to_free_space", passed=bool(dev < 1e-12),
                            computed=dev, expected=0.0,
                            detail="a closed cavity makes the memory kernel unity and returns the free-space Gaussian state exactly")]
    zero = dict(c)
    zero["C"] = np.zeros_like(np.asarray(c["C"]))
    z = cavity_ull_state(zero, Om, kappa=0.5, coupling=1e-3)
    out.append(ValidationResult("topology_statistics2026_cavity", "no_fluctuations_gives_a_coherent_state",
                                passed=bool(abs(z["n"]) < 1e-15 and abs(z["m"]) < 1e-15 and abs(z["min_variance"] - 0.5) < 1e-12),
                                computed=float(abs(z["n"])), expected=0.0,
                                detail="without current fluctuations the cavity mode stays exactly coherent, so the squeezing comes from the material and not from the cavity"))
    cg = hubbard_current_correlation(m, E0, w, n_cycles=3.0, pts_per_cycle=120, omega_max=Om)   # resolves the cavity memory
    sc = cavity_purcell_scan(cg, Om, (0.002, 0.004, 0.008, 0.016), coupling=1e-3)
    out.append(ValidationResult("topology_statistics2026_cavity", "output_coupling_trade",
                                passed=bool(sc["all_resolved"] and sc["monotone_decreasing"] and sc["flux_increasing"]),
                                computed=float(sc["intracavity_photons"][0] / sc["intracavity_photons"][-1]),
                                expected="over a finite pulse the stored population falls as the cavity is opened while the emitted flux rises; there is no steady state and no 1/kappa law",
                                detail=f"stored photons {np.round(sc['intracavity_photons'], 5).tolist()} and flux {np.round(sc['output_flux'], 6).tolist()} at kappa = 0.002, 0.01, 0.05, 0.25"))
    return out


def _pizzi2023_validator() -> list[ValidationResult]:
    """Interpolation between the coherence law and the undiluted limit."""
    from ..propagation import n_emitter_scaling
    from ..theory import correlated_emitter_g2, interruption_scan
    dev = [abs(correlated_emitter_g2(3.0, N, 0.0)["g2"] - n_emitter_scaling(1.0 + 0j, 1.0, 3.0, N)["g2"])
           for N in (1, 10, 1000)]
    out = [ValidationResult("pizzi2023", "independent_limit_is_the_coherence_law", passed=bool(max(dev) < 1e-12),
                            computed=float(max(dev)), expected=0.0,
                            detail="c = 0 reproduces propagation.n_emitter_scaling at 1, 10 and 1000 emitters")]
    full = [correlated_emitter_g2(3.0, N, 1.0)["g2"] for N in (2, 10, 1000)]
    out.append(ValidationResult("pizzi2023", "full_correlation_removes_the_dilution",
                                passed=bool(max(abs(g - 3.0) for g in full) < 1e-12), computed=float(full[-1]), expected=3.0,
                                detail="fully correlated emitters radiate with the single-emitter statistics at any number"))
    sc = interruption_scan(3.0, 100, (0.1, 0.5, 2.0, 5.0), tau=1.0)
    out.append(ValidationResult("pizzi2023", "interruption_controls_the_statistics",
                                passed=bool(sc["monotone"] and sc["g2"][0] < sc["g2"][-1]
                                            and sc["g2_independent"] < sc["g2"][0] and sc["g2"][-1] < sc["g2_fully_correlated"]),
                                computed=float(sc["g2"][-1]),
                                expected="interrupting the build-up later leaves more of the single-emitter statistics, between the independent and fully correlated limits",
                                detail=f"g2 {np.round(sc['g2'], 4).tolist()} between {sc['g2_independent']:.3f} and {sc['g2_fully_correlated']:.1f} at 100 emitters"))
    return out


def _lange2024noninteger_validator() -> list[ValidationResult]:
    """Floquet quasi-energies at zero field, propagator unitarity, and the
    peak classifier."""
    from ..theory import HubbardHHG, floquet_quasienergies, noninteger_offsets, noninteger_peaks
    w = 0.02
    m = HubbardHHG(L=3, t0=0.026, U=0.26)
    fq = floquet_quasienergies(m, 0.0, w, n_steps=60)
    static = np.sort(np.mod(np.linalg.eigvalsh(m._hamiltonian(0.0).toarray()) + w / 2, w) - w / 2)
    dev = float(np.max(np.abs(np.sort(fq["quasienergies"]) - static)))
    out = [ValidationResult("lange2024noninteger", "zero_field_floquet_identity", passed=bool(dev < 1e-12),
                            computed=dev, expected=0.0,
                            detail="at zero field the quasi-energies are the static eigenvalues folded into the first Floquet zone")]
    out.append(ValidationResult("lange2024noninteger", "propagator_unitarity", passed=bool(fq["unitarity_residual"] < 1e-10),
                                computed=float(fq["unitarity_residual"]), expected=0.0,
                                detail="the ordered one-period propagator is unitary"))
    h = np.linspace(0.0, 10.0, 400)
    sp = np.exp(-((h - 3.0) / 0.05) ** 2) + 0.5 * np.exp(-((h - 5.4) / 0.05) ** 2) + 1e-6
    pk = noninteger_peaks(h, sp)
    ok = bool(pk["n_noninteger"] == 1 and len(pk["integer_peaks"]) == 1
              and abs(pk["noninteger_peaks"][0] - 5.4) < 0.05 and abs(pk["integer_peaks"][0] - 3.0) < 0.05)
    out.append(ValidationResult("lange2024noninteger", "peak_classifier", passed=ok, computed=float(pk["n_noninteger"]), expected=1.0,
                                detail="a constructed spectrum with lines at 3 and 5.4 is split correctly by the integer test"))
    # the driven state in its half-filled sector, projected on the Floquet states: several populated states whose
    # quasi-energies differ by non-integer multiples of the drive give lines off the integers; one populated state
    # (no field, or no interaction on a closed shell, or a field too weak to leave the ground state's Floquet state) gives none
    off = noninteger_offsets(m, 0.008, w, n_keep=5, n_steps=60)
    weak = noninteger_offsets(m, 0.004, w, n_keep=5, n_steps=60)
    still = noninteger_offsets(m, 0.0, w, n_keep=5, n_steps=60)
    free = noninteger_offsets(HubbardHHG(L=2, t0=0.026, U=0.0), 0.008, w, n_keep=5, n_steps=60)
    out.append(ValidationResult("lange2024noninteger", "floquet_ladder_predicts_noninteger_lines",
                                passed=bool(off["has_noninteger"] and off["fractional_offsets"].size > 0 and not still["has_noninteger"]
                                            and not free["has_noninteger"]),
                                computed=float(off["strongest_noninteger_weight"]),
                                expected="a driven correlated ring populates several Floquet states of its half-filled sector whose quasi-energies differ by "
                                         "non-integer multiples of the drive; without a field, and without interaction on a closed shell, one state is populated",
                                detail=f"L = 3, U = 0.26, omega = 0.02, E0 = 0.008: populations {np.round(off['populations'], 4).tolist()}, fractional "
                                       f"offsets {np.round(off['fractional_offsets'], 3).tolist()} with pair weights "
                                       f"{[float(f'{x:.1e}') for x in off['pair_weights']]}; at E0 = 0.004 the largest population is "
                                       f"{float(np.max(weak['populations'])):.4f} (lines off the integers: {bool(weak['has_noninteger'])}); without a field "
                                       f"{len(still['populations'])} populated state, without interaction (L = 2, closed shell, E0 = 0.008) "
                                       f"{len(free['populations'])}"))
    return out


def _farley2025_validator() -> list[ValidationResult]:
    """Closed-form noise limits, the zero-point residue and the exact
    cancellation the measurement rests on."""
    from ..measure import (
        added_noise_cancellation,
        environment_spectral_density,
        junction_shot_noise,
        vacuum_third_cumulant,
    )
    j0 = junction_shot_noise(0.0, 0.1)
    jT = junction_shot_noise(1e-3, 0.0)
    dev = max(abs(j0["S2"] - j0["johnson_limit"]) / j0["johnson_limit"], abs(jT["S2"] - jT["shot_limit"]) / jT["shot_limit"])
    out = [ValidationResult("farley2025", "junction_noise_limits", passed=bool(dev < 1e-12), computed=float(dev), expected=0.0,
                            detail="Johnson-Nyquist at zero bias and full shot noise at zero temperature")]
    e0 = environment_spectral_density(6e9, 0.0)
    out.append(ValidationResult("farley2025", "zero_point_residue", passed=bool(abs(e0["thermal_part"]) < 1e-30 and e0["vacuum_part"] > 0),
                                computed=float(e0["thermal_part"]), expected=0.0,
                                detail="the environment keeps its zero-point half quantum as the temperature goes to zero"))
    t = vacuum_third_cumulant(1e-3, 0.02, 6e9)
    out.append(ValidationResult("farley2025", "third_cumulant_is_vacuum_dominated",
                                passed=bool(t["vacuum_fraction"] > 0.9 and abs(t["S3"]) > 0),
                                computed=float(t["vacuum_fraction"]),
                                expected="at 20 mK and 6 GHz the third cumulant is carried almost entirely by the zero-point part of the environment",
                                detail=f"vacuum fraction {t['vacuum_fraction']:.4f}"))
    rng = np.random.default_rng(0)
    x = rng.exponential(1.0, 400000) - 1.0
    n = rng.normal(0.0, 3.0, 400000)
    c = added_noise_cancellation(x, n)
    rel_k3 = abs(c["third_cumulant_shift"]) / abs(c["third_cumulant_source"])
    rel_var = c["variance_shift"] / c["variance_source"]
    out.append(ValidationResult("farley2025", "added_noise_cancels_from_the_third_cumulant",
                                passed=bool(rel_k3 < 0.1 and rel_var > 5.0), computed=float(rel_k3),
                                expected="an independent symmetric added noise leaves the third cumulant essentially unchanged while inflating the variance",
                                detail=f"third cumulant shifts by {100 * rel_k3:.1f} % while the variance grows by a factor {1 + rel_var:.1f}"))
    return out


def _stammer2026_symmetry_validator() -> list[ValidationResult]:
    """Circular selection rule, its dependence on the rotational order, and
    the orders that the fluctuations open through the helicity-zero channel."""
    from ..chiral_qhhg import CIRCULAR_SELECTION_ORDER, circular_quantum_lines
    gr = circular_quantum_lines(q_max=14, rotational_order=CIRCULAR_SELECTION_ORDER["graphene"], variance=0.0)
    mo = circular_quantum_lines(q_max=14, rotational_order=CIRCULAR_SELECTION_ORDER["mos2"], variance=0.0)
    rule_ok = bool(gr["allowed_classical"].tolist() == [1, 5, 7, 11, 13]
                   and mo["allowed_classical"].tolist() == [1, 2, 4, 5, 7, 8, 10, 11, 13, 14]
                   and gr["classical_limit_dark"] and mo["classical_limit_dark"])
    out = [ValidationResult("stammer2026_symmetry", "classical_selection_rule", passed=rule_ok,
                            computed=float(len(gr["allowed_classical"])), expected=5.0,
                            detail="a circular driver allows q = nN +- 1: orders 1, 5, 7, 11, 13 on the hexagonal material and 3n +- 1 on the three-fold one, with every other order exactly dark")]
    hel = np.asarray(gr["helicity"])[np.asarray(gr["allowed"])]
    hel3 = np.asarray(mo["helicity"])[np.asarray(mo["allowed"])]
    out.append(ValidationResult("stammer2026_symmetry", "helicity_of_the_allowed_orders",
                                passed=bool(hel.tolist() == [1, -1, 1, -1, 1] and hel3.tolist() == [1, -1] * 5),
                                computed=float(hel[0]), expected=1.0,
                                detail="the allowed orders alternate in helicity on both materials: the driver's for nN + 1, the opposite one for nN - 1"))
    dev = []
    for v_ in (0.01, 0.02, 0.04):
        d = circular_quantum_lines(q_max=14, rotational_order=6, variance=v_)
        dev.append(abs(d["activated_intensity"] / v_ - 2.0))          # the two opened lines below q = 14: 3 and 9
    out.append(ValidationResult("stammer2026_symmetry", "helicity_zero_channel_linear_in_variance",
                                passed=bool(max(dev) < 1e-12), computed=float(max(dev)), expected=0.0,
                                detail="the intensity the helicity-zero channel activates is linear in the field-fluctuation variance and vanishes with it"))
    out.append(ValidationResult("stammer2026_symmetry", "materials_differ_in_the_allowed_set",
                                passed=bool(set(gr["allowed_classical"].tolist()) != set(mo["allowed_classical"].tolist())
                                            and set(gr["allowed_classical"].tolist()) < set(mo["allowed_classical"].tolist())),
                                computed=float(len(mo["allowed_classical"]) - len(gr["allowed_classical"])),
                                expected="the hexagonal material allows a strict subset of the orders the three-fold one allows",
                                detail=f"hexagonal {gr['allowed_classical'].tolist()} against three-fold {mo['allowed_classical'].tolist()}"))
    # the orders the fluctuations open: q = 3j, odd only on the hexagonal material (the reference: 3 and 9 in graphene)
    grq = circular_quantum_lines(q_max=14, rotational_order=CIRCULAR_SELECTION_ORDER["graphene"], variance=0.1)
    moq = circular_quantum_lines(q_max=14, rotational_order=CIRCULAR_SELECTION_ORDER["mos2"], variance=0.1)
    even = np.asarray(grq["orders"]) % 2 == 0
    out.append(ValidationResult("stammer2026_symmetry", "fluctuations_open_the_orders_3j",
                                passed=bool(grq["opened_orders"].tolist() == [3, 9] and moq["opened_orders"].tolist() == [3, 6, 9, 12]
                                            and np.all(np.asarray(grq["intensity"])[even] == 0.0)),
                                computed=float(len(grq["opened_orders"])), expected=2.0,
                                detail=(f"hexagonal: opened {grq['opened_orders'].tolist()}, the orders 6n and every even order dark; "
                                        f"three-fold: opened {moq['opened_orders'].tolist()}")))
    # the same lines from a response that has the crystal's symmetry and nothing else: its spectrum under a circular
    # field with a counter-rotating part at the same frequency, at first order in that part
    worst, n_cases = 0, 0
    for N in (3, 4, 5, 6, 8):
        model = _symmetric_response_lines(N, q_max=14)
        lines = circular_quantum_lines(q_max=14, rotational_order=N, variance=0.1)
        for k, q in enumerate(np.asarray(lines["orders"]).tolist()):
            cl = {s for s in (+1, -1) if (q, s) in model["classical"]}
            first = {s for s in (+1, -1) if (q, s) in model["first_order"]}
            want_allowed, want_opened = bool(cl), bool(first) and not cl
            hs = cl or first
            want_h = next(iter(hs)) if len(hs) == 1 else 0
            ok = (bool(lines["allowed"][k]) == want_allowed and bool(lines["opened_line"][k]) == want_opened
                  and int(lines["helicity"][k]) == want_h and ((q, +1) in model["any_order"] or (q, -1) in model["any_order"]
                                                              or float(lines["intensity"][k]) == 0.0))
            worst += int(not ok)
            n_cases += 1
    out.append(ValidationResult("stammer2026_symmetry", "opened_orders_of_a_response_with_the_crystal_symmetry",
                                passed=bool(worst == 0), computed=float(worst), expected=0.0,
                                detail=(f"a polynomial response invariant under the rotation by 2 pi/N, driven by a circular field with a "
                                        f"counter-rotating part: its lines at zeroth and first order in that part are the allowed and the "
                                        f"opened lines of the rule, with their helicities, for N = 3, 4, 5, 6 and 8 ({n_cases} orders)")))
    return out


def _symmetric_response_lines(N: int, q_max: int = 14, degree: int = 17, seed: int = 0) -> dict:
    """The harmonic lines of a planar response with the symmetry of a crystal of rotational order ``N`` under a
    circular field with a small counter-rotating part of the same frequency.

    In the complex notation E = E_x + iE_y the response j = Σ c_ab E^a (E*)^b is invariant under the rotation by
    2π/N when a − b ≡ 1 (mod N) for every term (random complex coefficients, total degree up to ``degree``).  With
    E = e^{iωt} + δ e^{−iωt} its spectrum is a polynomial in δ and δ*: ``classical`` are the lines (q, helicity) at
    δ = 0, ``first_order`` the lines whose amplitude is linear in δ or δ*, and ``any_order`` the lines at a finite δ."""
    rng = np.random.default_rng(seed + N)
    terms = [(a, b, complex(rng.normal(), rng.normal())) for a in range(degree + 1) for b in range(degree + 1 - a)
             if (a - b - 1) % N == 0]
    n_t = 4 * (degree + 2)
    wt = 2 * np.pi * np.arange(n_t) / n_t

    def spectrum(delta: complex) -> np.ndarray:
        E = np.exp(1j * wt) + delta * np.exp(-1j * wt)
        j = sum(c * E**a * np.conj(E) ** b for a, b, c in terms)
        return np.fft.fft(j) / n_t                      # the coefficient of e^{ikωt}: helicity +1 at k = q, −1 at k = −q

    eps = 1e-5
    j0 = spectrum(0.0)
    lin = (np.abs(spectrum(eps) - spectrum(-eps)) + np.abs(spectrum(1j * eps) - spectrum(-1j * eps))) / (2 * eps)
    full = spectrum(0.3 + 0.2j)

    def lines(amp: np.ndarray) -> set:
        tol = 1e-6 * float(np.max(np.abs(amp)))
        return {(q, s) for q in range(1, q_max + 1) for s in (+1, -1) if abs(amp[(s * q) % n_t]) > tol}

    return {"classical": lines(j0), "first_order": lines(lin), "any_order": lines(full)}


def _rohlsberger2012_validator() -> list[ValidationResult]:
    """EIT with a superradiant and a subradiant 57Fe ensemble coupled by the cavity field (the Λ scheme of the
    reference, ``xray_qo.nuclear_eit_spectrum``)."""
    from ..xray_qo import nuclear_eit_spectrum
    d = np.linspace(-40.0, 40.0, 801)
    weak = nuclear_eit_spectrum(1e4, 0.3, kappa=500.0, gamma=1.0, control_coupling=1.0, detunings=d)
    strong = nuclear_eit_spectrum(1e4, 0.3, kappa=500.0, gamma=1.0, control_coupling=2.0, detunings=d)
    closed = {1.0: 4.0 / 5.0, 2.0: 16.0 / 17.0}                                  # 4 Omega^2 / (gamma^2 + 4 Omega^2)
    ok1 = (weak["dip_at_resonance"] and strong["dip_at_resonance"] and weak["reflectivity_window"] and strong["reflectivity_window"]
           and abs(weak["transparency"] - closed[1.0]) < 1e-12 and abs(strong["transparency"] - closed[2.0]) < 1e-12
           and 2 * 2.0 < strong["superradiant_width"])
    return [ValidationResult("rohlsberger2012", "second_ensemble_opens_a_transparency_dip", bool(ok1), float(strong["transparency"]),
                             "4 Omega^2/(gamma^2 + 4 Omega^2) = 0.941",
                             f"a subradiant ensemble at the node, coupled to the superradiant one by the cavity field (Omega = 1, 2 gamma, inside the superradiant width {strong['superradiant_width']:.1f} gamma), "
                             f"cancels the nuclear absorption at resonance: transparency {weak['transparency']:.3f} -> {strong['transparency']:.3f}, the closed form of the Lambda scheme, and the reflected line opens a window "
                             f"({weak['reflection_transparency']:.3f} -> {strong['reflection_transparency']:.3f} of the nuclear reflection removed); a second ensemble coupled to the probed mode itself "
                             "would only deepen the one superradiant dip (0.024 -> 0.468)"),
            ValidationResult("rohlsberger2012", "transparency_deepens_with_the_control_coupling",
                             bool(strong["transparency"] > weak["transparency"] and strong["reflection_transparency"] > weak["reflection_transparency"]),
                             float(strong["transparency"] - weak["transparency"]), "> 0",
                             "the window deepens as the cavity-mediated coupling grows, in the EIT regime (2 Omega below the superradiant width)")]


_VALIDATORS: dict[str, Callable[[], list[ValidationResult]]] = {
    "stammer2026_symmetry": _stammer2026_symmetry_validator,
    "pizzi2023": _pizzi2023_validator,
    "lange2024noninteger": _lange2024noninteger_validator,
    "farley2025": _farley2025_validator,
    "topology_statistics2026": _topology_statistics2026_validator,
    "topology_statistics2026_cavity": _cavity_ull_validator,
    "lange2024correlation": _lange2024correlation_validator,
    "lange2025exciton": _lange2025exciton_validator,
    "bicircular_leakage2026": _bicircular_leakage2026_validator,
    "cutoff_fluctuations2026": _cutoff_fluctuations2026_validator,
    "lange2025hierarchy": _lange2025hierarchy_validator,
    "riveradean2025mtef": _riveradean2025mtef_validator,
    "stammer2026_antibunching": _stammer2026_antibunching_validator,
    "gorlach2020": _gorlach2020_validator,
    "gorlach2023": _gorlach2023_validator,
    "iskhakov2012": _iskhakov2012_validator,
    "iskhakov2016": _iskhakov2016_validator,
    "perez2015": _perez2015_validator,
    "lewenstein2021": _lewenstein2021_validator,
    "theidel2026": _theidel2026_validator,
    "lyubarov2025": _lyubarov2025_validator,
    "rasputnyi2026": _rasputnyi2026_validator,
    "riveradean2025": _riveradean2025_validator,
    "lemieux2025": _lemieux2025_validator,
    "stammer2026_streaking": _stammer2026_streaking_validator,
    "yi2025": _yi2025_validator,
    "kern2026": _kern2026_validator,
    "manceau2017": _manceau2017_validator,
    "frascella2021": _frascella2021_validator,
    "theidel2024": _theidel_validator,
    "rasputnyi2024": _rasputnyi_validator,
    "heimerl2024": _heimerl_validator,
    "constant1999": _constant_validator,
    "lewenstein1994": _lewenstein1994_validator,
    "prabhu2026": _prabhu2026_validator,
    "lange2026ssh": _lange2026ssh_validator,
    "liu2026": _liu2026_validator,
    "sharapova2020": _sharapova2020_validator,
    "thekkadath2024": _thekkadath2024_validator,
    "manceau2019": _manceau2019_validator,
    "horoshko2019": _horoshko2019_validator,
    "riveradean2026": _riveradean2026_validator,
    "jiang2026": _jiang2026_validator,
    "heimerl2025": _heimerl2025_validator,
    "spasibko2017": _spasibko2017_validator,
    "borzsonyi2008": _borzsonyi_validator,
    "henke1993": _henke_validator,
    "rohlsberger2012": _rohlsberger2012_validator,
}


KNOWN_FAILURES: set = set()   # registered, documented failures
# the failed checks of the records, each with its class (benchmarks.failure_classes): none in this release
RECORD_KNOWN_FAILURES: dict = {
}
KNOWN_FAILURES.update(RECORD_KNOWN_FAILURES)

_CHECK_META: dict[tuple[str, str], dict] = {
    ("heimerl2024", "extreme_event_poisson_likelihood"): dict(kind="reference", measured=-128.0, parameter_source="paper"),
    ("heimerl2024", "photon_statistics_is_imprinted_on_the_electrons"): dict(kind="analytic", parameter_source="paper"),
    ("heimerl2024", "mode_number_tailors_the_electron_distribution"): dict(kind="signature", parameter_source="paper"),
    ("heimerl2024", "coherent_light_cannot_reach_the_extreme_events"): dict(kind="signature", parameter_source="paper"),
    ("rasputnyi2024", "superbunching_matches_the_double_factorial"): dict(kind="analytic", measured=945.0, parameter_source="n/a"),
    ("rasputnyi2024", "husimi_average_equals_the_moment_enhancement"): dict(kind="analytic", parameter_source="paper"),
    ("rasputnyi2024", "bsv_averaging_preserves_the_power_law_exponent"): dict(kind="analytic", parameter_source="paper"),
    ("rasputnyi2024", "measured_enhancement_is_below_the_statistical_ceiling"): dict(kind="reference", measured=15.0, parameter_source="paper"),
    ("rasputnyi2024", "one_bsv_measurement_spans_the_whole_power_dependence"): dict(kind="analytic", parameter_source="paper"),
    ("rasputnyi2024", "rare_events_reach_beyond_the_damage_threshold"): dict(kind="analytic", parameter_source="paper"),
    ("lange2025exciton", "free_limit_matches_the_bloch_band_source"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("lange2025exciton", "free_limit_has_no_connected_current_fluctuations"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("lange2025exciton", "interaction_turns_on_the_kernel"): dict(kind="signature", parameter_source="chosen"),
    ("lange2025exciton", "mott_chain_is_an_order_two_source"): dict(kind="analytic", parameter_source="n/a"),
    ("iskhakov2012", "stokes_nrf_closed_form"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("iskhakov2012", "classical_reference_is_far_above_one"): dict(kind="analytic", parameter_source="chosen"),
    ("iskhakov2012", "log_negativity_closed_form"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("iskhakov2012", "witness_survives_brightness"): dict(kind="signature", parameter_source="chosen"),
    ("iskhakov2016", "conditional_fano_limits"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("iskhakov2016", "fano_bounded_by_loss"): dict(kind="analytic", parameter_source="chosen"),
    ("iskhakov2016", "heralding_efficiency_inference"): dict(kind="inference", parameter_source="paper"),
    ("perez2015", "beamlike_brightness_gain"): dict(kind="signature", parameter_source="chosen"),
    ("perez2015", "aperture_gives_a_single_mode_beam"): dict(kind="signature", parameter_source="chosen"),
    ("perez2015", "fibre_phase_matching_tightens_with_pressure"): dict(kind="signature", parameter_source="chosen"),
    ("perez2015", "dispersionless_gap_identity_and_reshaping"): dict(kind="analytic", measured=0.0, parameter_source="chosen"),
    ("gorlach2020", "ensemble_reproduces_traced_numbers_not_correlations"): dict(kind="signature", parameter_source="illustrative"),
    ("gorlach2020", "classical_limit_and_scaling"): dict(kind="analytic", measured=0.0, uncertainty=0.02, parameter_source="chosen"),
    ("gorlach2020", "product_state_identity"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("gorlach2020", "driver_harmonic_correlation"): dict(kind="signature", parameter_source="chosen"),
    ("gorlach2020", "husimi_validity_edge"): dict(kind="signature", parameter_source="chosen"),
    ("gorlach2023", "yield_tracks_quadrature_variance"): dict(kind="signature", parameter_source="chosen"),
    ("stammer2026_antibunching", "witness_closed_forms"): dict(kind="analytic", measured=0.0, uncertainty=5e-4, parameter_source="n/a"),
    ("stammer2026_antibunching", "loss_invariance_of_g2"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("stammer2026_antibunching", "dilution_and_shot_scaling"): dict(kind="analytic", measured=2.0, parameter_source="paper"),
    ("stammer2026_antibunching", "antibunching_is_a_few_emitter_observable"): dict(kind="signature", parameter_source="chosen"),
    ("lange2025hierarchy", "decision_table_is_complete"): dict(kind="analytic", measured=5.0, parameter_source="n/a"),
    ("lange2025hierarchy", "markov_closed_form"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("lange2025hierarchy", "markov_validity_edge"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2025mtef", "routes_agree_where_applicable"): dict(kind="signature", parameter_source="chosen"),
    ("cutoff_fluctuations2026", "fano_closed_forms"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("cutoff_fluctuations2026", "ponderomotive_bound_on_the_slope"): dict(kind="signature", parameter_source="chosen"),
    ("cutoff_fluctuations2026", "coherent_reference_and_sub_sql_witness"): dict(kind="analytic", measured=0.204559, parameter_source="n/a"),
    ("cutoff_fluctuations2026", "linear_transduction_holds_above_one_knee_step"): dict(kind="signature", parameter_source="chosen"),
    ("lange2024correlation", "uncorrelated_limit_is_exactly_coherent"): dict(kind="analytic", measured=0.0, uncertainty=1e-9, parameter_source="n/a"),
    ("lange2024correlation", "correlation_is_hermitian"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("lange2024correlation", "closed_shell_condition"): dict(kind="analytic", parameter_source="n/a"),
    ("lange2024correlation", "interaction_switches_on_fluctuations"): dict(kind="signature", parameter_source="chosen"),
    ("lange2025exciton", "zero_interaction_regression"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("lange2025exciton", "exciton_binds_with_interaction"): dict(kind="signature", parameter_source="chosen"),
    ("lange2025exciton", "interaction_switches_on_squeezing_at_the_exciton"): dict(kind="signature", parameter_source="chosen"),
    ("lange2025exciton", "nyquist_alias_identity_and_guard"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("bicircular_leakage2026", "classical_limit_is_dark"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("bicircular_leakage2026", "forbidden_intensity_linear_in_variance"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("topology_statistics2026", "counting_estimator_closed_forms"): dict(kind="analytic", measured=0.0, uncertainty=1e-6, parameter_source="n/a"),
    ("topology_statistics2026", "invariant_matches_the_closed_form"): dict(kind="analytic", measured=1.0, parameter_source="n/a"),
    ("topology_statistics2026", "dark_mode_divergence_is_visible"): dict(kind="signature", parameter_source="chosen"),
    ("topology_statistics2026_cavity", "cavity_reduces_to_free_space"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("topology_statistics2026_cavity", "no_fluctuations_gives_a_coherent_state"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("topology_statistics2026_cavity", "output_coupling_trade"): dict(kind="signature", parameter_source="chosen"),
    ("pizzi2023", "independent_limit_is_the_coherence_law"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("pizzi2023", "full_correlation_removes_the_dilution"): dict(kind="analytic", measured=3.0, parameter_source="n/a"),
    ("pizzi2023", "interruption_controls_the_statistics"): dict(kind="signature", parameter_source="chosen"),
    ("lange2024noninteger", "zero_field_floquet_identity"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("lange2024noninteger", "propagator_unitarity"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("lange2024noninteger", "peak_classifier"): dict(kind="analytic", measured=1.0, parameter_source="n/a"),
    ("lange2024noninteger", "floquet_ladder_predicts_noninteger_lines"): dict(kind="signature", parameter_source="chosen"),
    ("farley2025", "junction_noise_limits"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("farley2025", "zero_point_residue"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("farley2025", "third_cumulant_is_vacuum_dominated"): dict(kind="signature", parameter_source="chosen"),
    ("farley2025", "added_noise_cancels_from_the_third_cumulant"): dict(kind="analytic", parameter_source="chosen"),
    ("stammer2026_symmetry", "classical_selection_rule"): dict(kind="analytic", measured=5.0, parameter_source="n/a"),
    ("stammer2026_symmetry", "helicity_of_the_allowed_orders"): dict(kind="analytic", measured=1.0, parameter_source="n/a"),
    ("stammer2026_symmetry", "helicity_zero_channel_linear_in_variance"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("stammer2026_symmetry", "materials_differ_in_the_allowed_set"): dict(kind="signature", parameter_source="chosen"),
    ("stammer2026_symmetry", "fluctuations_open_the_orders_3j"): dict(kind="analytic", measured=2.0, parameter_source="n/a"),
    ("stammer2026_symmetry", "opened_orders_of_a_response_with_the_crystal_symmetry"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("lewenstein1994", "cutoff_law_3p17"): dict(kind="analytic", measured=3.17, parameter_source="n/a"),
    ("prabhu2026", "bicircular_selection_rule"): dict(kind="analytic", measured=0.0, parameter_source="chosen"),
    ("prabhu2026", "allowed_helicity_alternation"): dict(kind="analytic", measured=1.0, parameter_source="chosen"),
    ("prabhu2026", "forbidden_order_activation"): dict(kind="signature", parameter_source="chosen"),
    ("prabhu2026", "chi_square_limit_of_activated_g2"): dict(kind="analytic", measured=3.0, parameter_source="n/a"),
    ("prabhu2026", "classical_floor_falls_with_the_pulse_length"): dict(kind="signature", parameter_source="chosen"),
    ("prabhu2026", "inversion_keeps_h3_near_its_floor"): dict(kind="signature", parameter_source="chosen"),
    ("prabhu2026", "squeezed_fluctuations_open_the_forbidden_orders"): dict(kind="signature", parameter_source="illustrative"),
    ("prabhu2026", "the_classical_forbidden_orders_are_a_numerical_floor"): dict(kind="signature", parameter_source="illustrative"),
    ("lange2026ssh", "winding_and_edge_states"): dict(kind="analytic", measured=1.0, parameter_source="n/a"),
    ("lange2026ssh", "edge_energy_scaling"): dict(kind="analytic", measured=1.0, parameter_source="n/a"),
    ("lange2026ssh", "squeezing_near_gap_both_phases"): dict(kind="signature", parameter_source="chosen"),
    ("lange2026ssh", "size_dependent_discrimination"): dict(kind="signature", parameter_source="chosen"),
    ("horoshko2019", "twin_beam_eigenvalue_multiplicity"): dict(kind="analytic", measured=2.0, parameter_source="n/a"),
    ("horoshko2019", "multi_pair_pairwise_degeneracy"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("horoshko2019", "resolved_basis_is_arm_localized"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("horoshko2019", "physical_source_degeneracy"): dict(kind="signature", parameter_source="chosen"),
    ("manceau2019", "truncated_moments_closed_form"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("manceau2019", "indefinite_mean_at_measured_exponent"): dict(kind="analytic", measured=0.31, parameter_source="paper"),
    ("manceau2019", "hill_estimator_recovers_the_exponent"): dict(kind="synthetic", measured=1.31, uncertainty=0.05, parameter_source="paper"),
    ("manceau2019", "sample_mean_diverges"): dict(kind="signature", parameter_source="chosen"),
    ("thekkadath2024", "commuting_generators_no_correction"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("thekkadath2024", "magnus_ratio_linear_in_gain"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("thekkadath2024", "magnus2_improves_on_first_order"): dict(kind="analytic", parameter_source="chosen"),
    ("thekkadath2024", "gain_induced_group_delay"): dict(kind="signature", parameter_source="chosen"),
    ("sharapova2020", "lowgain_schmidt_closed_form"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("sharapova2020", "separable_source_identity"): dict(kind="analytic", measured=3.0, parameter_source="n/a"),
    ("sharapova2020", "lowgain_limit_of_the_solver"): dict(kind="analytic", measured=1.0, parameter_source="chosen"),
    ("sharapova2020", "gain_dependence_of_modes"): dict(kind="signature", parameter_source="chosen"),
    ("sharapova2020", "bogoliubov_identity"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("liu2026", "coherent_limit_vacuum_term"): dict(kind="analytic", measured=0.0, parameter_source="chosen"),
    ("liu2026", "inheritance_linear_response"): dict(kind="analytic", measured=0.0, parameter_source="chosen"),
    ("liu2026", "moment_ordering_squeezed_vacuum"): dict(kind="analytic", measured=0.191, parameter_source="n/a"),
    ("liu2026", "validity_edge_large_fluctuations"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "channel_composition_closed_form"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("riveradean2026", "coherent_driver_stays_pure"): dict(kind="analytic", measured=1.0, parameter_source="chosen"),
    ("riveradean2026", "coherent_driver_loses_the_energy_of_its_ionization"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "bsv_decoherence_with_length"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "bsv_coherence_converged_in_the_intensity_nodes"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "node_phases_fan_out_along_the_medium"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "narrow_distribution_decoheres_less"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "harmonic_of_one_node_follows_the_constant_formula"): dict(kind="analytic", measured=0.0, parameter_source="chosen"),
    ("riveradean2026", "harmonic_below_the_ionization_threshold_is_not_absorbed"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "squeezing_of_the_unabsorbed_harmonic_grows_with_the_medium"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "absorbed_harmonic_saturates_within_the_medium"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "absorption_caps_the_squeezing_of_the_absorbed_harmonic"): dict(kind="signature", parameter_source="chosen"),
    ("riveradean2026", "phase_mismatch_bounds_the_unabsorbed_harmonic"): dict(kind="signature", parameter_source="chosen"),
    ("jiang2026", "moment_closed_forms"): dict(kind="analytic", measured=22.5, parameter_source="n/a"),
    ("jiang2026", "effective_nonlinearity_of_boost"): dict(kind="inference", parameter_source="paper"),
    ("jiang2026", "tunnelling_boost_tail_ordering"): dict(kind="signature", parameter_source="chosen"),
    ("heimerl2025", "postselected_cutoffs_grow_with_photon_number"): dict(kind="signature", parameter_source="chosen"),
    ("heimerl2025", "sharp_edge_only_under_postselection"): dict(kind="signature", parameter_source="chosen"),
    ("heimerl2025", "cutoff_exponent_reference"): dict(kind="reference", measured=0.65, uncertainty=0.2, parameter_source="chosen"),
    ("heimerl2024", "coherent_nonlinearity_order"): dict(kind="quantitative", measured=4.4, uncertainty=0.3, parameter_source="paper: Source Data; fitted: the slope of the coherent means"),
    ("heimerl2024", "bsv_nonlinearity_order"): dict(kind="quantitative", measured=4.0, uncertainty=0.3, parameter_source="paper: Source Data; fitted: the slope of the BSV means"),
    ("heimerl2024", "bsv_fano_10.4nJ"): dict(kind="quantitative", measured=3.0058, uncertainty=0.1631, parameter_source="paper: Source Data; fitted: M and the compression scale, to the six Fano factors"),
    ("heimerl2024", "bsv_fano_12.1nJ"): dict(kind="quantitative", measured=4.4247, uncertainty=0.4480, parameter_source="paper: Source Data; fitted: M and the compression scale, to the six Fano factors"),
    ("heimerl2024", "bsv_fano_13.4nJ"): dict(kind="quantitative", measured=5.0748, uncertainty=0.3605, parameter_source="paper: Source Data; fitted: M and the compression scale, to the six Fano factors"),
    ("heimerl2024", "bsv_fano_14.9nJ"): dict(kind="quantitative", measured=6.1330, uncertainty=0.3453, parameter_source="paper: Source Data; fitted: M and the compression scale, to the six Fano factors"),
    ("heimerl2024", "bsv_fano_16.5nJ"): dict(kind="quantitative", measured=9.2396, uncertainty=1.1420, parameter_source="paper: Source Data; fitted: M and the compression scale, to the six Fano factors"),
    ("heimerl2024", "bsv_fano_18.2nJ"): dict(kind="quantitative", measured=13.8938, uncertainty=1.1322, parameter_source="paper: Source Data; fitted: M and the compression scale, to the six Fano factors"),
    ("heimerl2024", "bsv_fano_chi2"): dict(kind="summary", parameter_source="paper: Source Data; fitted: M and the compression scale, to the six Fano factors"),
    ("heimerl2024", "bsv_fano_chi2_one_mode_number"): dict(kind="reference", parameter_source="paper"),
    ("heimerl2024", "bsv_tail_ge30_electrons"): dict(kind="quantitative", measured=7.5000e-03, uncertainty=8.660e-04, parameter_source="paper: Source Data; fitted: M and the compression scale, to the six Fano factors (the tail is not used in the fit)"),
    ("jiang2026", "keldysh_regime_at_published_conditions"): dict(kind="reference", parameter_source="paper: 1,580 nm, 1e13 W/cm^2 (Methods)"),
    ("spasibko2017", "bsv_g2"): dict(kind="quantitative", measured=2.97, uncertainty=0.06, parameter_source="paper"),
    ("spasibko2017", "bsv_g3"): dict(kind="quantitative", measured=14.8, uncertainty=0.6, parameter_source="paper"),
    ("spasibko2017", "bsv_g4"): dict(kind="quantitative", measured=108.0, uncertainty=9.0, parameter_source="paper"),
    ("spasibko2017", "bsv_gn_chi2"): dict(kind="summary", parameter_source="paper"),
    ("spasibko2017", "bsv_gn_through_source_model"): dict(kind="summary", parameter_source="paper",
                                                          note="g3 and g4 predicted by the PDC source fitted to the measured g2"),
    ("spasibko2017", "bsv_gn_marginalized_over_the_participation"): dict(kind="summary", parameter_source="paper",
                                                                         note="The mode-number nuisance from the measured g2"),
    ("spasibko2017", "enhancement_n2"): dict(kind="quantitative", measured=2.86, uncertainty=0.08, parameter_source="paper"),
    ("spasibko2017", "enhancement_n3"): dict(kind="quantitative", measured=13.6, uncertainty=0.8, parameter_source="paper"),
    ("spasibko2017", "enhancement_n4"): dict(kind="reference", measured=71.0, uncertainty=6.0, parameter_source="paper",
                                             note="both sides transcribed from the paper; no library model enters"),
    ("spasibko2017", "enhancement_chi2"): dict(kind="summary", parameter_source="paper"),
    ("spasibko2017", "fhg_bunching_ideal_bsv"): dict(kind="reference", measured=184.0, parameter_source="paper"),
    ("lewenstein1994", "spa_total_spectrum_vs_periodic_sfa"): dict(kind="analytic", parameter_source="n/a"),
    ("lewenstein1994", "spa_orbit_amplitudes_vs_periodic_sfa"): dict(kind="analytic", parameter_source="n/a"),
    ("lewenstein1994", "spa_short_long_relative_phase"): dict(kind="analytic", parameter_source="n/a"),
    ("lewenstein1994", "plain_spa_fails_where_saddles_coalesce"): dict(kind="signature", unit="dB", parameter_source="n/a"),
    # lewenstein2021 — closed forms of the paper
    ("lewenstein2021", "kitten_wigner_closed_form"): dict(kind="analytic", measured=-1.0 / 3.141592653589793, parameter_source="n/a"),
    ("lewenstein2021", "conditioned_cat_negativity"): dict(kind="analytic", parameter_source="n/a"),
    ("lewenstein2021", "photon_subtracted_negativity_invariant"): dict(kind="analytic", measured=-1.0 / 3.141592653589793, parameter_source="n/a"),
    ("lewenstein2021", "negativity_volume_witness"): dict(kind="analytic", measured=2 * 2.718281828459045 ** -0.5 - 1, parameter_source="n/a"),
    # theidel2026 (preprint)
    ("theidel2026", "heralded_sub_poissonian"): dict(kind="signature", parameter_source="chosen"),
    ("theidel2026", "qng_witnessed"): dict(kind="signature", parameter_source="chosen"),
    ("theidel2026", "qng_depth_near_bound"): dict(kind="signature", parameter_source="chosen", note="record value approximate"),
    # lyubarov2025
    ("lyubarov2025", "mathieu_gap_growth"): dict(kind="analytic", parameter_source="paper: delta"),
    ("lyubarov2025", "photon_spectrum_across_the_gap"): dict(kind="analytic", parameter_source="chosen: delta, T"),
    ("lyubarov2025", "cluster_nullifier_law"): dict(kind="analytic", parameter_source="chosen: r"),
    ("lyubarov2025", "ptc_pairs_as_quantum_channels"): dict(kind="signature", parameter_source="chosen: T = 0.9"),
    # rasputnyi2026 (preprint)
    ("rasputnyi2026", "deterministic_s_shape"): dict(kind="signature", parameter_source="paper: N, duration; chosen: gamma"),
    ("rasputnyi2026", "squeezed_coherent_mixture"): dict(kind="analytic", parameter_source="chosen: r, eta"),
    ("rasputnyi2026", "mixture_decomposition_and_negativity"): dict(kind="analytic", parameter_source="chosen: r, eta"),
    # riveradean2025
    ("riveradean2025", "forbidden_activation_and_growth"): dict(kind="signature", parameter_source="chosen: nbar, r"),
    ("riveradean2025", "classical_limit_fade"): dict(kind="signature", parameter_source="chosen: nbar"),
    ("riveradean2025", "fluctuation_induced_witness"): dict(kind="analytic", parameter_source="chosen: r"),
    ("riveradean2025", "squeezed_cd_sensitivity"): dict(kind="signature", parameter_source="chosen: r"),
    # lemieux2025
    ("lemieux2025", "super_bunched_cascade"): dict(kind="analytic", measured=105.0 / 9.0, parameter_source="paper: M = 1 model", note="closed-form cascade of the seeded-sideband model; measured sideband g2 not in record"),
    ("lemieux2025", "seed_sideband_entanglement"): dict(kind="signature", parameter_source="chosen: r, orders"),
    # stammer2026_streaking (preprints)
    ("stammer2026_streaking", "phase_retrieval_round_trip"): dict(kind="reproduction", measured=1.572, uncertainty=None, unit="rad", parameter_source="paper: (phi, theta, r)", note="round trip of the library model at the published input phases"),
    ("stammer2026_streaking", "certifies_where_g2_blind"): dict(kind="signature", parameter_source="chosen: nbar, M"),
    ("stammer2026_streaking", "squeezed_reference_field_sensing"): dict(kind="signature", parameter_source="chosen: r"),
    # yi2025
    ("yi2025", "bridge_generates_squeezing"): dict(kind="signature", parameter_source="chosen: kappa_p, kappa_c"),
    ("yi2025", "near_resonant_strongest"): dict(kind="signature", parameter_source="chosen: Omega, Delta grid"),
    ("yi2025", "genuine_cs_violation_multipath"): dict(kind="signature", parameter_source="chosen"),
    ("yi2025", "pump_control_growth"): dict(kind="signature", parameter_source="chosen"),
    # kern2026 — calibrated preset
    ("kern2026", "mean_duration"): dict(kind="calibrated", measured=27.2, uncertainty=None, unit="fs", parameter_source="fitted: gain, t_char", note="preset fitted to the mean and std; reproducibility of the fit"),
    ("kern2026", "duration_std"): dict(kind="calibrated", measured=5.5, uncertainty=None, unit="fs", parameter_source="fitted: gain, t_char", note="shot-to-shot std of durations, not an uncertainty of the mean"),
    ("kern2026", "durations_fit_on_two_branches"): dict(kind="calibrated", parameter_source="fitted: phase-matching width, t_char", note="two sources fitted to the same two numbers; no prediction is tested"),
    # theidel2024 — synthetic dipole, chosen coupling
    ("theidel2024", "displaced_squeezed_state"): dict(kind="signature", parameter_source="chosen: synthetic dipole, coupling 1.5e-4", note="not run on any parameter of the experiment"),
    ("theidel2024", "rank_one_state_at_cauchy_schwarz_boundary"): dict(kind="analytic", measured=0.0, parameter_source="n/a"),
    ("theidel2024", "cauchy_schwarz_violation_multipath"): dict(kind="signature", parameter_source="chosen",
                                                               note="rank-two engine, not the gas-HHG source of the record"),
    ("theidel2024", "low_schmidt_number"): dict(kind="analytic", parameter_source="n/a",
                                                note="K = 1 identically for the rank-one state; record value approximate"),
    # rasputnyi2024
    ("rasputnyi2024", "bsv_driver_g2"): dict(kind="analytic", measured=3.0, uncertainty=0.15, parameter_source="n/a", note="property of single-mode squeezed vacuum, not of the HHG model"),
    ("rasputnyi2024", "heavy_intensity_tail"): dict(kind="analytic", measured=0.02535, parameter_source="n/a", note="P(I > 5<I>) = erfc(sqrt(5/2)) for the chi-square(1/2) law"),
    ("rasputnyi2024", "super_poissonian_harmonics"): dict(kind="signature", parameter_source="chosen: I^5 response", note="measured harmonic statistics not in record"),
    # heimerl2024
    ("heimerl2024", "extreme_event_probability"): dict(kind="signature", parameter_source="paper: mean, threshold; chosen: order, tail floor", note="threshold 1e-8 set by the library; measured probability not in record"),
    ("heimerl2024", "poissonian_contrast"): dict(kind="analytic", parameter_source="paper: mean, threshold"),
    ("heimerl2024", "electron_bunching"): dict(kind="signature", parameter_source="chosen: order"),
    # constant1999
    ("constant1999", "absorption_limited_saturation"): dict(kind="analytic", measured=1.0, parameter_source="n/a"),
    ("constant1999", "design_criteria_half_max"): dict(kind="analytic", parameter_source="paper: 3 L_abs, 5 L_abs"),
    ("constant1999", "plasma_dispersion_limits_the_bsv_extension"): dict(kind="signature", parameter_source="illustrative"),
    # borzsonyi2008 / henke1993 — transcribed constants
    ("borzsonyi2008", "refractivity_Ar"): dict(kind="reference", measured=2.8e-4, uncertainty=1.4e-5, parameter_source="paper", note="library constant transcribed from the same table"),
    ("borzsonyi2008", "refractivity_Ne"): dict(kind="reference", measured=6.7e-5, uncertainty=3.35e-6, parameter_source="paper", note="transcribed"),
    ("borzsonyi2008", "refractivity_He"): dict(kind="reference", measured=3.4e-5, uncertainty=1.7e-6, parameter_source="paper", note="transcribed"),
    ("henke1993", "sigma_Ar_26eV"): dict(kind="reference", measured=33.0, uncertainty=8.25, unit="Mb", parameter_source="paper", note="transcribed; record value approximate"),
    ("henke1993", "sigma_Ar_cooper_48eV"): dict(kind="reference", measured=0.7, uncertainty=0.175, unit="Mb", parameter_source="paper", note="transcribed; record value approximate"),
    # rohlsberger2012 — EIT with resonant nuclei in a cavity
    ("rohlsberger2012", "second_ensemble_opens_a_transparency_dip"): dict(kind="signature", parameter_source="chosen"),
    ("rohlsberger2012", "transparency_deepens_with_the_control_coupling"): dict(kind="signature", parameter_source="chosen"),
}

def _earlier_names() -> tuple[dict, dict]:
    """The checks a stored suite of ultrafastq 2.x or 3.1 names differently (``ultrafastq.data.renamed()["checks"]``):
    renamed within their record, and moved to another record."""
    from ..data import renamed
    same, moved = {}, {}
    for old, new in renamed()["checks"].items():
        (rec, chk), (nrec, nchk) = old.split("/", 1), new.split("/", 1)
        if rec == nrec:
            same[(rec, chk)] = nchk
        else:
            moved[(rec, chk)] = (nrec, nchk)
    return same, moved


#: Checks a stored suite names differently: (record, earlier name) -> the current name, and (earlier record, earlier
#: name) -> (record, name).  Each stored check takes its successor's metadata, so the suite still loads (its record is
#: stale, not an error), and reproduce.compare_suites compares it with the successor.
RENAMED_CHECKS: dict[tuple[str, str], str]
MOVED_CHECKS: dict[tuple[str, str], tuple[str, str]]
RENAMED_CHECKS, MOVED_CHECKS = _earlier_names()


#: Records that rest on the dataset of another record (its source and its provenance): record -> that dataset's key.
_RECORD_DATASET = {"topology_statistics2026_cavity": "topology_statistics2026"}


def _record_provenance(key: str) -> str:
    """Structured provenance stance of a record (``BenchmarkDataset.provenance``)."""
    try:
        return get_benchmark(_RECORD_DATASET.get(key, key)).provenance
    except KeyError:
        return "n/a"


# survey records: registered from their own module (records + validators + kinds), consulted here
def _load_survey_records() -> None:
    from .records_survey import SURVEY_META, SURVEY_VALIDATORS, prediction_known_failures
    _VALIDATORS.update(SURVEY_VALIDATORS)
    _CHECK_META.update(SURVEY_META)
    KNOWN_FAILURES.update(prediction_known_failures())     # registered predictions scored inconsistent (recorded outcomes)


def _apply_meta(r: ValidationResult, *, stored: bool = False) -> ValidationResult:
    """Give a check its central metadata (kind, measured value, provenance). A value set inline must agree with the
    central table; with ``stored``, a check read from a record that another version computed keeps the texts it was
    stored with (its record is stale, not an error)."""
    key = (r.benchmark, r.check)
    if key not in _CHECK_META and key in RENAMED_CHECKS:      # a stored check under its earlier name
        key = (r.benchmark, RENAMED_CHECKS[key])
    elif key not in _CHECK_META and key in MOVED_CHECKS:      # ... or under its earlier record
        key = MOVED_CHECKS[key]
    meta = _CHECK_META.get(key, {})
    for k, v in meta.items():
        if not getattr(r, k):
            setattr(r, k, v)
        elif getattr(r, k) != v and not stored:     # a class set inline agrees with the central table (no drift)
            raise ValueError(f"{r.benchmark}/{r.check}: {k} {getattr(r, k)!r} set inline disagrees with the metadata {v!r}")
    if not r.provenance:
        r.provenance = _record_provenance(r.benchmark)
    if not r.kind:
        raise KeyError(f"unclassified validation check {r.benchmark}/{r.check}")
    if r.kind not in KINDS:
        raise ValueError(f"unknown kind {r.kind!r} for {r.benchmark}/{r.check}")
    return r


def run_validation_suite(keys: Optional[list[str]] = None,
                         verbose: bool = False) -> dict:
    """Run the benchmark validators (all by default).

    Every check carries a ``kind`` (see :data:`KINDS`); the summary counts
    checks per kind so that "N/N pass" is never read as "N quantitative
    reproductions of experiments".  Residuals and pulls are available on
    each :class:`ValidationResult` and tabulated by
    :func:`validation_dashboard`.

    Returns
    -------
    dict
        ``"results"`` — list of :class:`ValidationResult`;
        ``"n_passed"``, ``"n_total"``, ``"all_passed"``;
        ``"by_kind"`` — {kind: (passed, total)};
        ``"n_with_residual"`` — checks with a recorded measured value;
        ``"limits"`` — the comparisons outside the documented domain of what they test
        (:mod:`ultrafastq.benchmarks.limits`): reported, not counted among the checks.
    """
    keys = keys if keys is not None else list(_VALIDATORS)
    from ..citation import note  # what to cite for this session (ultrafastq.cite)
    for k in keys:
        note("record", k)
    results: list[ValidationResult] = []
    for k in keys:
        if k not in _VALIDATORS:
            raise KeyError(f"no validator for {k!r}")
        checks = _VALIDATORS[k]()
        foreign = sorted({r.benchmark for r in checks} - {k})
        if foreign:                                         # a check carries the name of the record that computes it
            raise ValueError(f"the record {k!r} labels checks with the names {foreign}")
        results.extend(_apply_meta(r) for r in checks)
    from .runner import summarize_suite
    out = summarize_suite(results)                          # the checks, their counts and the limits of validity
    if verbose:
        for r in out["results"]:
            mark = "PASS" if r.passed else "FAIL"
            res = "" if r.residual is None else f" residual={r.residual:+.3g}"
            print(f"[{mark}] [{r.kind}] {r.benchmark}/{r.check}: "
                  f"computed={r.computed:.4g} ({r.expected}){res}")
        for r in out["limits"]:
            print(f"[LIMIT] {r.benchmark}/{r.check}: computed={r.computed:.4g} ({r.expected})")
    return out


def validation_dashboard(results: Optional[list] = None,
                         fmt: str = "rows") -> object:
    """Predicted / measured / residual table of the validation suite.

    Parameters
    ----------
    results : list of ValidationResult, optional
        Defaults to a fresh :func:`run_validation_suite` run.
    fmt : {"rows", "text", "markdown", "latex"}
        ``"rows"`` returns a list of dicts (one per check); the string
        formats render the same table.
    """
    if results is None:
        results = run_validation_suite()["results"]
    order = {k: i for i, k in enumerate(KINDS)}
    rows = []
    for r in sorted(results, key=lambda r: (order[r.kind], r.benchmark, r.check)):
        rows.append({
            "kind": r.kind, "benchmark": r.benchmark + (" (P)" if r.provenance == "preprint" else ""),
            "check": r.check, "provenance": r.provenance,
            "computed": r.computed, "measured": r.measured,
            "residual": r.residual, "pull": r.pull, "unit": r.unit,
            "parameter_source": r.parameter_source, "passed": r.passed,
            "note": r.note or r.detail,
        })
    if fmt == "rows":
        return rows

    def num(x):
        return "—" if x is None else (f"{x:.4g}" if abs(x) < 1e4 else f"{x:.2e}")

    header = ["kind", "benchmark", "check", "computed", "measured", "residual", "pull", "source", "pass"]
    table = [[r["kind"], r["benchmark"], r["check"], num(r["computed"]),
              num(r["measured"]), num(r["residual"]), num(r["pull"]),
              r["parameter_source"], "yes" if r["passed"] else "NO"] for r in rows]
    if fmt == "text":
        widths = [max(len(str(x)) for x in col) for col in zip(header, *table)]
        lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths))]
        lines += ["  ".join(str(x).ljust(w) for x, w in zip(t, widths)) for t in table]
        return "\n".join(lines)
    if fmt == "markdown":
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(str(x) for x in t) + " |" for t in table]
        return "\n".join(lines)
    if fmt == "latex":
        def esc(x):
            x = str(x).replace("_", "\\_\\allowbreak{}").replace("%", "\\%").replace("<", "$<$").replace(">", "$>$")
            # the notes and names carry plain-text algebra; ^, ~ and # are TeX-active
            return x.replace("^", "\\textasciicircum{}").replace("~", "\\textasciitilde{}").replace("#", "\\#")

        def num(x):
            if x in ("—", None):
                return "---"
            try:
                v = float(x)
            except ValueError:
                return esc(x)
            if not np.isfinite(v):                  # NaN or infinite (a value that a record could not determine)
                return "---"
            if v == 0.0 or 1e-3 <= abs(v) < 1e4:
                return f"${v:.4g}$"
            mant, exp = f"{v:.2e}".split("e")
            return f"${mant}\\times10^{{{int(exp)}}}$"
        lines = [" & ".join([esc(t[0]), esc(t[1]) + " / " + esc(t[2]), num(t[3]), num(t[4]), num(t[5]), esc(t[7])]) + " \\\\"
                 for t in table]
        return "\n".join(lines)
    raise ValueError("fmt must be rows, text, markdown or latex")


def residuals_against_digitized(key: str, model_fn: Callable, quantity: Optional[str] = None) -> dict:
    """Residuals of a model against a digitized curve attached to a record.

    ``model_fn(x) -> y`` is evaluated at the digitized abscissae; the
    return value carries ``"residuals"``, ``"rms"``, the relative RMS and,
    when ``y_err`` is present, ``"chi2"`` and ``"chi2_per_point"``.  Attach
    curves with :func:`ultrafastq.benchmarks.load_digitized_csv`; no
    digitized curves are shipped with the library (see the provenance
    stance in :mod:`ultrafastq.benchmarks.datasets`).
    """
    import numpy as np

    ds = get_benchmark(key)
    if not ds.digitized:
        raise ValueError(f"no digitized data attached to {key!r}")
    name = quantity if quantity is not None else next(iter(ds.digitized))
    d = ds.digitized[name]
    x, y = np.asarray(d["x"], float), np.asarray(d["y"], float)
    ym = np.asarray(model_fn(x), float)
    res = ym - y
    out = {"quantity": name, "x": x, "y_measured": y, "y_model": ym,
           "residuals": res, "rms": float(np.sqrt(np.mean(res**2))),
           "relative_rms": float(np.sqrt(np.mean(res**2)) / max(np.sqrt(np.mean(y**2)), 1e-300)),
           "n_points": int(len(x))}
    if d.get("y_err") is not None:
        err = np.asarray(d["y_err"], float)
        chi2 = float(np.sum((res / err) ** 2))
        out.update({"chi2": chi2, "chi2_per_point": chi2 / len(x)})
    return out

_load_survey_records()
