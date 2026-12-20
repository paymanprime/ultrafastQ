# SPDX-License-Identifier: MIT
"""Calibrated streaking certification.

Identifiability.  A streaking trace determines ``κ√2|α|`` (first moment)
and ``κ²Var(X̂)`` (second moment); it does not determine κ.  The
vacuum-units retrieval of :func:`fit_moments_with_uncertainty` divides by
the ``coupling`` metadata of the trace and is therefore exact only for
simulated traces.  For measured data the shot-noise reference ``κ²/2``
must come from a calibration run — a coherent dressing field in the same
mode with the same photoelectron source — and its statistical uncertainty
must enter the certification statistic.  :func:`calibration_reference`
fits the calibration run, :func:`certify_against_calibration` performs
the test on the *difference* of the two runs' variance coefficients, in
which κ and σ₀² cancel identically (same mode, same source, flat
envelope); no independent knowledge of κ or |α| is required.

Classical null.  Every classical mixture of coherent states (amplitude,
phase, CEP, delay-jitter noise, release-time blur) has a field-variance
minimum at or above the vacuum level with a 2ω-modulated excess
(:func:`ultrafastq.quantum_streaking.classical_noise_trace`).  The
squeezed run's coefficients are compared with the best member of that
family (calibration + non-negative classical excess) by a likelihood-ratio
statistic with a parametric-bootstrap p-value
(:func:`classical_alternative_test`), and
:func:`false_certification_rate` evaluates the false-certification rate
of the whole chain under a classical null by Monte Carlo, including the
calibration's own sampling noise.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from .statistics import _standard_errors, _weighted_fit, sample_streaking_counts


def _variance_coefficients(trace: dict, n_iter: int = 3) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted fit of ``var − σ₀² = c0 f² + c2 f² cos 2ωτ + s2 f² sin 2ωτ``
    with model-based (IRLS) weights; returns (β, C, χ²)."""
    tau, f = trace["delays"], trace["envelope"]
    w = trace["omega"]
    y = trace["var_p"] - trace["sigma0_sq"]
    A = np.column_stack([f**2, f**2 * np.cos(2 * w * tau), f**2 * np.sin(2 * w * tau)])
    n_e = np.asarray(trace["n_per_delay"], dtype=float)
    _, se_v = _standard_errors(trace)
    se = np.full_like(y, max(float(np.mean(se_v)), 1e-300))
    fourth = trace.get("variance_se") == "fourth_moment" and "mu4_p" in trace
    if fourth:                                   # the per-delay kurtosis, from the detected samples
        v_obs = np.clip(np.asarray(trace["var_p"], float), 1e-300, None)
        kurt = np.asarray(trace["mu4_p"], float) / v_obs**2
    for _ in range(n_iter):
        beta, C = _weighted_fit(A, y, se)
        v_model = np.clip(A @ beta + trace["sigma0_sq"], 1e-300, None)
        if fourth:
            se = v_model * np.sqrt(np.maximum(kurt - (n_e - 3.0) / (n_e - 1.0), 1e-12) / n_e)
        else:
            se = v_model * np.sqrt(2.0 / (n_e - 1.0))
    chi2 = float(np.sum(((y - A @ beta) / se) ** 2))
    return beta, C, chi2


def _first_moment_amplitude(trace: dict) -> tuple[float, float]:
    """Amplitude ``κ√2|α|B`` of the first-moment oscillation and its SE."""
    tau, f, w = trace["delays"], trace["envelope"], trace["omega"]
    se_m, _ = _standard_errors(trace)
    A1 = np.column_stack([f * np.cos(w * tau), f * np.sin(w * tau), np.ones_like(tau)])
    (c, s_, _p0), C1 = _weighted_fit(A1, trace["mean_p"], se_m)
    amp = float(np.hypot(c, s_))
    g = np.array([c / max(amp, 1e-300), s_ / max(amp, 1e-300), 0.0])
    return amp, float(np.sqrt(g @ C1 @ g))


def calibration_reference(coherent_trace: dict) -> dict:
    """Shot-noise reference from a coherent-state calibration run.

    Fits the variance coefficients ``(c0, c2, s2)`` of the calibration
    trace and the amplitude ``A₁ = κ√2|α|B`` of its first moment.  For an
    impulsive coherent field the 2ω terms vanish and ``c0 = κ²/2``.  With
    a finite wavepacket the coherent run carries the classical blur:
    ``c0 = κ²[½ + |α|²(1 − B²)]`` and ``a₂ = |(c2, s2)| = κ²|α|²(1 − B²)B²``,
    so that the blur factor and the vacuum level are identified from the
    calibration alone: ``B² = 1 − 2a₂/A₁²``, ``κ²/2 = c0 − a₂/B²``.  The
    reference is the full coefficient vector with its covariance (the
    blur is a nuisance shared with the squeezed run at equal |α| and
    wavepacket and is subtracted, not assumed away), plus the identified
    vacuum level with a delta-method standard error.

    Returns
    -------
    dict
        ``"beta"``, ``"cov"``, ``"level_momentum"`` (= c0), ``"se"``,
        ``"vacuum_level_momentum"`` (= κ²/2 identified), ``"se_vacuum_level"``,
        ``"blur_factor_sq"`` (B²), ``"kappa_sq_est"`` (= 2 × vacuum level),
        ``"blur_2w_amplitude"``, ``"first_moment_amplitude"``, ``"chi2"``.
    """
    beta, C, chi2 = _variance_coefficients(coherent_trace)
    c0 = float(beta[0])
    a2_raw = float(np.hypot(beta[1], beta[2]))
    a2 = float(np.sqrt(max(a2_raw**2 - np.trace(C[1:, 1:]), 0.0)))
    A1, se_A1 = _first_moment_amplitude(coherent_trace)
    # gradient of a2 w.r.t. (c2, s2)
    a_dir = max(a2_raw, 1e-300)
    g_a2 = np.array([0.0, beta[1] / a_dir, beta[2] / a_dir])
    se_a2 = float(np.sqrt(g_a2 @ C @ g_a2))
    if a2 > 3.0 * se_a2 and A1**2 > 2.0 * a2:
        B2 = 1.0 - 2.0 * a2 / A1**2
        blur_mean = a2 / B2
        vac = c0 - blur_mean
        den = (A1**2 - 2.0 * a2) ** 2
        dv_dc0, dv_da2, dv_dA1 = 1.0, -A1**4 / den, 4.0 * a2**2 * A1 / den
        g = np.array([dv_dc0, dv_da2 * g_a2[1], dv_da2 * g_a2[2]])
        se_vac = float(np.sqrt(g @ C @ g + (dv_dA1 * se_A1) ** 2))
        blurred = True
    else:
        B2, blur_mean, vac, se_vac, blurred = 1.0, 0.0, c0, float(np.sqrt(C[0, 0])), False
    return {"beta": beta, "cov": C, "level_momentum": c0,
            "se": float(np.sqrt(C[0, 0])),
            "vacuum_level_momentum": float(vac), "se_vacuum_level": se_vac,
            "blur_factor_sq": float(B2), "blur_mean_momentum": float(blur_mean),
            "blur_detected": blurred,
            "kappa_sq_est": float(2.0 * vac),
            "blur_2w_amplitude": a2, "first_moment_amplitude": A1, "chi2": chi2,
            "n_delays": int(len(coherent_trace["delays"]))}


def _vertex_null_z(cov: np.ndarray, n_null: int = 40000, seed: int = 0) -> np.ndarray:
    """The statistic ``z`` of :func:`certify_against_calibration` at the vertex of the classical cone (no excess, no
    2ω modulation: a coherent run against its coherent calibration), simulated from the excess covariance ``cov``:
    ``d ~ N(0, cov)``, with the same Rayleigh-debiased amplitude and delta-method error as the test.  The vertex is the
    least favourable classical null: there the debiased amplitude is never negative and the estimated minimum is
    biased low, while far along the cone's surface ``z`` tends to N(0, 1)."""
    cov = np.asarray(cov, dtype=float)
    rng = np.random.default_rng(seed)
    d = rng.multivariate_normal(np.zeros(3), cov, size=int(n_null), method="eigh")
    a_raw = np.hypot(d[:, 1], d[:, 2])
    a_deb = np.sqrt(np.maximum(a_raw**2 - np.trace(cov[1:, 1:]), 0.0))
    safe = np.where(a_raw > 0, a_raw, 1.0)
    u1 = np.where(a_raw > 0, d[:, 1] / safe, 1.0)
    u2 = np.where(a_raw > 0, d[:, 2] / safe, 0.0)
    var = (cov[0, 0] - 2.0 * (u1 * cov[0, 1] + u2 * cov[0, 2])
           + u1**2 * cov[1, 1] + 2.0 * u1 * u2 * cov[1, 2] + u2**2 * cov[2, 2])
    return (a_deb - d[:, 0]) / np.sqrt(np.maximum(var, 1e-300))


def vertex_critical_value(cov: np.ndarray, confidence: float = 0.95, n_null: int = 40000, seed: int = 0) -> float:
    """The critical value of :func:`certify_against_calibration` at ``confidence``: the ``confidence`` quantile of its
    statistic at the least favourable classical null (:func:`_vertex_null_z`). For the usual design (delays over whole
    periods, so that the 2ω coefficients have twice the variance of the mean and no correlation) it is 1.91 at 95 % and
    2.63 at 99 %, against the normal 1.645 and 2.33. With the default 40 000 draws the 95 % point carries a Monte Carlo
    error of about ±0.009, the same for every call with the same seed: 1.913 with the default seed against 1.895 from 2
    million draws."""
    return float(np.quantile(_vertex_null_z(cov, n_null, seed), float(confidence)))


def certify_against_calibration(trace: dict, calibration: dict,
                                confidence: float = 0.95,
                                typed: bool = False, *, critical: str = "vertex",
                                n_null: int = 40000, seed: int = 0) -> dict:
    """Certification against a MEASURED shot-noise reference.

    Let ``β`` be the squeezed run's variance coefficients and ``β_c`` the
    calibration's.  The excess ``d = β − β_c`` is, in momentum units,
    ``κ²[V_mean,eff − ½, quantum 2ω terms]`` (the classical blur and σ₀²
    cancel for equal |α| and wavepacket, same mode and source).  The
    excess minimum ``Δ_min = d₀ − |d_2ω|`` equals ``κ²(V_min,eff − ½)``;
    squeezing is certified iff ``Δ_min < 0`` beyond the combined
    uncertainty of both fits, ``z = −Δ_min / SE(Δ_min)``, with SE from the
    delta method on ``C + C_c``.  The Rayleigh bias of ``|d_2ω|`` is
    removed as in the vacuum-units fit.  The ratio
    ``V_min,eff/V_vac = 1 + Δ_min/(κ²/2)`` is reported with the vacuum
    level identified from the calibration run itself; it needs no
    independent κ.

    Critical value.  ``z`` is not normal under the classical null: at the
    vertex of the classical cone (a coherent run against its coherent
    calibration) the debiased amplitude ``|d_2ω|`` is never negative, so the
    estimated minimum is biased low and ``z`` is shifted up.  The default
    ``critical="vertex"`` takes the critical value (and the p-value) from the
    distribution of ``z`` at that least favourable null, simulated from the
    fitted ``C + C_c`` (``n_null`` draws, ``seed``; :func:`vertex_critical_value`), so that the false-certification rate is at
    most ``1 − confidence`` over the classical family: measured 0.048 ± 0.004
    at nominal 0.05 (2400 coherent runs with their own calibration runs,
    300 electrons per delay, 300 delays) and 0.033 ± 0.010 at 2000 electrons
    per delay (300 runs).  ``critical="normal"`` takes the normal quantile,
    whose measured rate is 0.088 ± 0.012 at
    nominal 0.05 (600 runs) and 0.023 at nominal 0.01.  The upper bound on
    ``V_min/V_vac`` and the dB lower bound use the same critical value.

    Precision of the critical value: the ``n_null`` = 40 000 draws come from
    a fixed ``seed``, so every run uses the same draws, and the Monte Carlo
    error of the 95 % point is an offset common to all runs.  Its spread over
    seeds is about ±0.009 in z for the usual design.  With the default seed
    the 95 % point is 1.913, where 2 million draws give 1.895; the test is
    therefore conservative by about 0.002 in the false-certification rate.
    A larger ``n_null`` reduces the error as 1/sqrt(n_null).
    """
    if critical not in ("vertex", "normal"):
        raise ValueError("critical must be 'vertex' or 'normal'")
    beta, C, chi2 = _variance_coefficients(trace)
    bc, Cc = calibration["beta"], calibration["cov"]
    d = beta - bc
    Cd = C + Cc
    a_raw = float(np.hypot(d[1], d[2]))
    a_deb = float(np.sqrt(max(a_raw**2 - np.trace(Cd[1:, 1:]), 0.0)))
    a_dir = max(a_raw, 1e-300)
    d_min = d[0] - a_deb
    g = np.array([1.0, -d[1] / a_dir, -d[2] / a_dir])
    se = float(np.sqrt(g @ Cd @ g))
    z = -d_min / se if se > 0 else float("inf")
    z_crit_normal = float(norm.ppf(confidence))
    if critical == "vertex":
        z_null = _vertex_null_z(Cd, n_null, seed)
        z_crit = float(np.quantile(z_null, float(confidence)))
        p_value = float((np.sum(z_null >= z) + 1.0) / (z_null.size + 1.0))
    else:
        z_crit, p_value = z_crit_normal, float(norm.sf(z))
    c0c = float(bc[0])
    vac = float(calibration.get("vacuum_level_momentum", c0c))
    se_vac = float(calibration.get("se_vacuum_level", 0.0))
    ratio = 1.0 + d_min / vac if vac > 0 else float("nan")
    # SE of the ratio: excess and vacuum-level uncertainties (delta method)
    se_ratio = (np.sqrt((se / vac) ** 2 + (d_min * se_vac / vac**2) ** 2)
                if vac > 0 else float("nan"))
    ratio_upper = ratio + z_crit * se_ratio
    _det = trace.get("detector")
    _limited = bool(_det is not None and getattr(_det, "background_per_delay", 0.0) > 1.0)
    _out = {
        "background_limited": _limited,
        "certified": bool(z > z_crit and not _limited),
        "confidence": float(confidence),
        "z": float(z), "p_value": p_value, "z_critical": z_crit, "critical": critical,
        "z_critical_normal": z_crit_normal, "p_value_normal": float(norm.sf(z)),
        "excess_min_momentum": float(d_min), "se_excess_min": se,
        "v_min_over_vacuum": float(ratio),
        "v_min_over_vacuum_upper": float(ratio_upper),
        "db_below_shot_noise": float(-10.0 * np.log10(ratio)) if ratio > 0 else float("inf"),
        "db_lower_bound": float(-10.0 * np.log10(ratio_upper)) if ratio_upper > 0 else float("inf"),
        "excess_coefficients": d, "excess_cov": Cd,
        "se_v_min_over_vacuum": float(se_ratio),
        "calibration_level": c0c, "calibration_se": float(np.sqrt(Cc[0, 0])),
        "vacuum_level_momentum": vac, "se_vacuum_level": se_vac,
        "chi2_unconstrained": chi2,
        "identifiability": "kappa and sigma0_sq cancel in the difference of the two runs; "
                           "only the ratio to the measured coherent reference is used",
    }
    _out["n_per_delay"] = int(round(float(np.mean(trace["n_per_delay"])))) if "n_per_delay" in trace else 0
    _out["test"] = "certify_against_calibration"
    if typed:
        from ..results import Certification
        return Certification.from_test(_out, test=_out["test"], trace=trace)
    return _out


def classical_alternative_test(trace: dict, calibration: dict, n_boot: int = 200,
                               rng: Optional[np.random.Generator] = None, *, null: str = "vertex") -> dict:
    """Likelihood-ratio test against the best classical mixture.

    H0 (classical): the excess over the calibration, ``d = β − β_c``, has a
    non-negative minimum, ``d₀ ≥ |d_2ω|`` — every classical mixture
    (amplitude, phase, delay-jitter noise, blur) lies in this family.  When
    the unconstrained fit satisfies the inequality, H0 is accepted with
    ``Δχ² = 0``; otherwise the constrained optimum lies on the boundary
    ``d = B(1, cos θ, sin θ)``, ``B ≥ 0``.  H1: unconstrained β.  The
    statistic ``Δχ² = χ²_H0 − χ²_H1`` is referred to its parametric
    bootstrap distribution, resampling both the squeezed run's sample
    variances and the calibration coefficients (the null lies on the
    boundary B ≥ 0, so the asymptotic χ² reference is not used).  A small
    p-value rejects every classical mixture at once.

    Null of the bootstrap. ``Δχ²`` is the squared distance from the estimate to the classical cone, and over the cone
    its distribution is stochastically largest at the vertex (no excess and no 2ω modulation: a coherent run against its
    calibration), the least favourable null. The default ``null="vertex"`` resamples there, so the size is at most
    nominal over the whole classical family. ``null="fitted"`` resamples at the fitted H0 point, the projection of the
    estimate onto the cone: for runs at the vertex that projection lies on the cone's surface, where ``Δχ²`` is
    smaller, and the test is over-sized. Measured on coherent runs against their own
    calibration runs (300 electrons per delay, 120 delays, 200 resamples), the rejection rates at nominal 0.05, 0.10 and
    0.20 are 0.087, 0.175 and 0.319 with the fitted null (160 runs; binomial s.e. 0.017-0.032) and 0.039, 0.092 and
    0.214 with the vertex (360 runs; s.e. 0.010-0.021).
    """
    if null not in ("vertex", "fitted"):
        raise ValueError("null must be 'vertex' or 'fitted'")
    rng = np.random.default_rng(0) if rng is None else rng
    tau, f = trace["delays"], trace["envelope"]
    w = trace["omega"]
    A = np.column_stack([f**2, f**2 * np.cos(2 * w * tau), f**2 * np.sin(2 * w * tau)])
    bc = np.asarray(calibration["beta"], dtype=float)
    Cc = np.asarray(calibration["cov"], dtype=float)

    def chi2_of(tr, bc=bc):
        y = tr["var_p"] - tr["sigma0_sq"]
        n_e = np.asarray(tr["n_per_delay"], dtype=float)
        beta, C, chi2_free = _variance_coefficients(tr)
        v_model = np.clip(A @ beta + tr["sigma0_sq"], 1e-300, None)
        se = v_model * np.sqrt(2.0 / (n_e - 1.0))

        def chi2_h0(params):
            B, th = params
            b0 = bc + abs(B) * np.array([1.0, np.cos(th), np.sin(th)])
            return float(np.sum(((y - A @ b0) / se) ** 2))

        d = beta - bc
        th0 = float(np.arctan2(d[2], d[1]))
        if d[0] >= np.hypot(d[1], d[2]):
            # the unconstrained fit is itself a classical mixture (excess
            # minimum >= 0): H0 is satisfied, Delta chi2 = 0
            return chi2_free, chi2_free, (float(np.hypot(d[1], d[2])), th0 % (2 * np.pi), float(d[0]) - float(np.hypot(d[1], d[2]))), se, beta
        best = None
        for B0 in (0.0, abs(d[0]), np.hypot(d[1], d[2])):
            res = minimize(chi2_h0, [B0, th0], method="Nelder-Mead",
                           options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 2000})
            if best is None or res.fun < best.fun:
                best = res
        return chi2_free, float(best.fun), (abs(best.x[0]), best.x[1] % (2 * np.pi), 0.0), se, beta

    chi2_h1, chi2_h0, (B_hat, th_hat, E_hat), se, beta = chi2_of(trace)
    delta = max(chi2_h0 - chi2_h1, 0.0)
    if null == "vertex":
        b_null = bc.copy()
    else:
        b_null = bc + B_hat * np.array([1.0, np.cos(th_hat), np.sin(th_hat)]) + np.array([E_hat, 0.0, 0.0])
    v_null = A @ b_null + trace["sigma0_sq"]
    n_e = np.asarray(trace["n_per_delay"], dtype=float)
    deltas = []
    for _ in range(int(n_boot)):
        bt = dict(trace)
        # parametric bootstrap under H0 of BOTH runs: the per-delay sample
        # variances of the squeezed run and the calibration coefficients
        # (whose sampling noise enters the excess d = beta - beta_c)
        bt["var_p"] = v_null * rng.chisquare(n_e - 1.0) / (n_e - 1.0)
        bc_b = rng.multivariate_normal(bc, Cc)
        c1, c0, _, _, _ = chi2_of(bt, bc=bc_b)
        deltas.append(max(c0 - c1, 0.0))
    deltas = np.array(deltas)
    p_boot = float((np.sum(deltas >= delta) + 1.0) / (len(deltas) + 1.0))
    return {"delta_chi2": float(delta), "p_value_bootstrap": p_boot,
            "classical_excess_amplitude": float(B_hat), "classical_excess_phase": float(th_hat),
            "classical_excess_offset": float(E_hat),
            "chi2_h0": float(chi2_h0), "chi2_h1": float(chi2_h1),
            "rejects_classical": bool(p_boot < 0.05), "n_boot": int(n_boot), "null": null,
            "bootstrap_deltas": deltas}


def false_certification_rate(
    null_trace: dict, calibration_trace: dict, electrons_per_delay: int = 300,
    n_runs: int = 100, confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Empirical false-certification rate of the calibrated test under a
    classical null.

    ``null_trace`` is an exact trace of the null hypothesis (a coherent
    state or any :func:`classical_noise_trace` output); ``calibration_trace``
    an exact coherent calibration.  Each run samples both with
    ``electrons_per_delay`` electrons per delay and applies
    :func:`certify_against_calibration`.  The nominal rate is
    ``1 − confidence``; the binomial standard error is returned.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    hits = 0
    zs = []
    for _ in range(int(n_runs)):
        cal = calibration_reference(sample_streaking_counts(calibration_trace, electrons_per_delay, rng))
        out = certify_against_calibration(sample_streaking_counts(null_trace, electrons_per_delay, rng), cal, confidence)
        hits += int(out["certified"])
        zs.append(out["z"])
    rate = hits / float(n_runs)
    return {"rate": rate, "nominal": 1.0 - confidence,
            "se": float(np.sqrt(rate * (1 - rate) / n_runs)) if 0 < rate < 1 else float(np.sqrt(1.0 / n_runs)) / 2,
            "n_runs": int(n_runs), "z_values": np.array(zs)}


def certification_budget(trace: dict, calibration_trace: dict, electrons_per_delay: int, spectrometer=None,
                         confidence: float = 0.95) -> dict:
    """The predicted streaking certification with a detector: the expected excess minimum Delta_min of
    :func:`certify_against_calibration`, its standard error, the expected z and the electrons per delay needed for z to
    reach the critical value (the test's own, :func:`vertex_critical_value`). From the exact traces and the
    analyser's closed-form moments (``ElectronSpectrometer.moments_given_background``). The per-delay variance errors
    use the fourth moment, sqrt((mu4 - v^2 (n-3)/(n-1)) / n). Background counts are rare and large: one count about 1 a.u. from the peak lifts
    a delay's variance by tens of per cent. The analysis weights each delay by its own measured kurtosis and so
    effectively drops contaminated delays. The prediction therefore averages the information, sum_k P(k)/se_k^2, over
    the Poisson number k of background counts rather than using the expected fourth moment, which overstates the error
    about eightfold for 0.5 counts per delay.

    The standard error is returned as a ``uq`` budget with three statistical contributions that add in quadrature:
    sampling of the squeezed run and of the calibration run with an ideal analyser, and the analyser's added noise
    (resolution and background)."""
    from ..povm.electron_spectrometer import ElectronSpectrometer
    from ..uq import Budget, Contribution, UncertainValue
    ideal = ElectronSpectrometer()
    det = spectrometer or ideal
    n = float(electrons_per_delay)

    from scipy.stats import poisson

    def delay(d, m, v):
        """The adaptive estimator's view of one delay: the background count k is Poisson; given k the variance has
        the fourth-moment error se_k; the per-delay kurtosis weights make the precision the expected information
        sum_k P(k)/se_k^2 and the expectation the information-weighted mean of v_k."""
        b = d.background_per_delay
        ks = np.arange(0, int(poisson.ppf(1 - 1e-9, b)) + 2) if b > 0 else np.array([0])
        pk = poisson.pmf(ks, b) if b > 0 else np.array([1.0])
        vk, ik = [], []
        for k in ks:
            x = d.moments_given_background(m, v, n, int(k))
            sek2 = max(x["mu4"] - x["var"] ** 2 * (x["n"] - 3.0) / (x["n"] - 1.0), 1e-300) / x["n"]
            vk.append(x["var"])
            ik.append(1.0 / sek2)
        vk, ik = np.array(vk), np.array(ik)
        info = float(np.sum(pk * ik))
        return float(np.sum(pk * ik * vk) / info), 1.0 / np.sqrt(info)

    def run(tr, d):
        tau, f, w = tr["delays"], tr["envelope"], tr["omega"]
        A = np.column_stack([f**2, f**2 * np.cos(2 * w * tau), f**2 * np.sin(2 * w * tau)])
        vs = [delay(d, m, v) for m, v in zip(tr["mean_p"], tr["var_p"])]
        v = np.array([x[0] for x in vs])
        se = np.array([x[1] for x in vs])
        beta, C = _weighted_fit(A, v - tr["sigma0_sq"], se)
        return beta, C

    def predict(d):
        b, C = run(trace, d)
        bc, Cc = run(calibration_trace, d)
        dd = b - bc
        a = float(np.hypot(dd[1], dd[2]))
        g = np.array([1.0, -dd[1] / max(a, 1e-300), -dd[2] / max(a, 1e-300)])
        return float(dd[0] - a), float(np.sqrt(g @ C @ g)), float(np.sqrt(g @ Cc @ g)), C + Cc
    dmin, se_s, se_c, cov = predict(det)
    _, se_s0, se_c0, _ = predict(ideal)
    se = float(np.hypot(se_s, se_c))
    se0 = float(np.hypot(se_s0, se_c0))
    extra = float(np.sqrt(max(se**2 - se0**2, 0.0)))
    z = -dmin / se if se > 0 else float("inf")
    z_crit = vertex_critical_value(cov, confidence)        # the test's own critical value
    budget = Budget((Contribution("sampling, squeezed run (ideal analyser)", "statistical", se_s0, se_s0),
                     Contribution("sampling, calibration run (ideal analyser)", "statistical", se_c0, se_c0),
                     Contribution("analyser: resolution and background", "statistical", extra, extra,
                                  note=f"efficiency {det.efficiency}, resolution {det.resolution}, relative {det.relative_resolution}, "
                                       f"background {det.background_per_delay} per delay")))
    limited = det.background_per_delay > 1.0
    return {"excess_min": UncertainValue(dmin, budget, label="Delta_min (momentum units)"), "se": se, "se_ideal_detector": se0,
            "background_limited": bool(limited),
            "note": ("background-limited: with more than one background count per delay most delays are contaminated, the per-delay "
                     "kurtosis weights fail and the analysis understates its error (3.5-fold at 3 counts per delay); restrict each "
                     "delay to a software window around the streaked peak") if limited else "",
            "z_expected": float(z), "z_critical": z_crit,
            "electrons_needed": float(n * (z_crit / z) ** 2) if z > 0 else float("inf"),
            "electrons_needed_ideal_detector": float(n * (z_crit * se0 / max(-dmin, 1e-300)) ** 2) if dmin < 0 else float("inf")}
