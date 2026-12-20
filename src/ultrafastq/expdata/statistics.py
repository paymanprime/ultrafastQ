# SPDX-License-Identifier: MIT
"""Finite-statistics layer: error bars and certification confidence.

Upgrades every retrieval in :mod:`ultrafastq.quantum_streaking` and
the click witnesses from point estimates on noiseless traces to
statistically calibrated inference on finite data:

* :func:`sample_streaking_counts` — the forward model: N electrons per
  delay drawn from the exact trace's momentum law (Gaussian for an
  impulsive trace; the mixture over release times or over the shots of
  a classical phase spread otherwise) → empirical trace with sampling
  noise. Per-delay standard errors: ``SE(mean) = √(var/n)``,
  ``SE(var) = var·√(2/(n−1))`` (Gaussian) or from the fourth moment.
* :func:`fit_moments_with_uncertainty` — the streaking moment fits as
  WEIGHTED least squares with parameter covariance
  ``(AᵀWA)^{-1}`` and delta-method propagation to the physical
  quantities (|α|, φ, var_min, r, θ_s).
* :func:`certify_squeezing_with_confidence` — a one-sided z-test of
  ``var_min < vacuum``: p-value, dB-below-shot-noise confidence
  interval, and certification AT a stated confidence level —
  optionally cross-checked by parametric bootstrap
  (:func:`bootstrap_trace_refit`: mean ~ N(m, v/n),
  var ~ v·χ²_{n−1}/(n−1) per delay).
* :func:`required_electrons` — inverse experiment design: the
  electrons-per-delay needed to certify a given squeezing at a stated
  confidence AND power (deterministic, from the analytic weighted-fit
  covariance).
* :func:`click_witness_with_uncertainty` — Q_B from measured click
  frequencies with multinomial bootstrap CI and confidence-graded
  sub-binomial certification.

No physics-paper benchmark record: this module's anchors are
STATISTICAL CALIBRATION tests (coverage of the error bars, false-
certification rate under the null, power at the designed sample size).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import chi2, norm

from ..hhg_click_statistics import sub_binomial_witness
from .io import empirical_trace

# ---------------------------------------------------------------------------
# forward sampling
# ---------------------------------------------------------------------------

def sample_streaking_counts(trace: dict, electrons_per_delay: int,
                            rng: Optional[np.random.Generator] = None,
                            spectrometer=None) -> dict:
    """Draw N electrons per delay from the exact trace's momentum law →
    an empirical trace with realistic sampling noise (per-delay sample
    means and unbiased sample variances).

    The law is the trace's (``"momentum_law"``): a Gaussian of its mean
    and variance for an impulsive trace or a classical mixture with
    amplitude noise alone; for a trace with a photoelectron wavepacket
    (:func:`ultrafastq.quantum_streaking.streaking_trace`) each electron
    takes its own release time and the Gaussian of that time, and for a
    classical mixture with a phase spread
    (:func:`ultrafastq.quantum_streaking.classical_noise_trace`: phase
    noise, delay jitter, release times) each takes its own amplitude and
    phase. Those two laws are not Gaussian, so the sampled trace is
    flagged for fourth-moment standard errors of the variances
    (``"variance_se": "fourth_moment"``): the sample variance of such
    electrons does not follow the chi-square law.

    ``spectrometer`` (``povm.electron_spectrometer.ElectronSpectrometer``)
    passes each delay's electrons through the analyser: efficiency,
    resolution, acceptance window and background. A non-ideal analyser
    flags the trace for fourth-moment standard errors as well, because
    background makes the counts non-Gaussian. An ideal one draws no
    random numbers, so the trace is the one without a detector."""
    rng = rng or np.random.default_rng()
    n = int(electrons_per_delay)
    det = spectrometer if (spectrometer is not None and not spectrometer.is_ideal) else None
    law = str(trace.get("momentum_law", "gaussian"))
    samples = [p if det is None else det.detect(p, rng) for p in _draw_momenta(trace, law, n, rng)]
    out = empirical_trace(trace["delays"], samples,
                          omega=trace["omega"],
                          coupling=trace["coupling"],
                          sigma0_sq=trace["sigma0_sq"],
                          envelope=trace.get("envelope"))
    out["provenance"] = "sampled:" + str(trace.get("provenance", ""))
    if det is not None or law != "gaussian":
        out["variance_se"] = "fourth_moment"
    if det is not None:
        out["detector"] = det
    return out


def _draw_momenta(trace: dict, law: str, n: int, rng: np.random.Generator):
    """``n`` momenta at each delay of an exact trace, drawn from its momentum law (delay by delay, as a generator)."""
    if law == "release_time_mixture":                 # each electron its release time, then the Gaussian of that time
        from ..quantum_streaking.streaking import release_time_moments
        tau_e = float(trace["wavepacket"]["tau_e"])
        for k in range(len(trace["delays"])):
            mean, var = release_time_moments(trace, k, rng.normal(0.0, tau_e, n))
            yield rng.normal(mean, np.sqrt(var))
    elif law == "classical_mixture":                  # each electron its shot: an amplitude and a phase of the field
        s_a, s = float(trace["noise"]["amplitude"]), float(trace["phase_spread"])
        kap, f = float(trace["coupling"]), np.asarray(trace["envelope"], dtype=float)
        amp = np.sqrt(2.0) * float(trace["alpha_abs"])
        for tt, ff in zip(trace["delays"], f):
            a = 1.0 + (rng.normal(0.0, s_a, n) if s_a > 0 else 0.0)
            theta = float(trace["omega"]) * tt - float(trace["phi"]) + rng.normal(0.0, s, n)
            yield rng.normal(float(trace["p0"]) - kap * ff * amp * a * np.cos(theta),
                             np.sqrt(float(trace["sigma0_sq"]) + 0.5 * (kap * ff) ** 2))
    elif law == "gaussian":
        for m, v in zip(trace["mean_p"], trace["var_p"]):
            yield rng.normal(m, np.sqrt(v), n)
    else:
        raise ValueError(f"unknown momentum law {law!r} (gaussian, release_time_mixture or classical_mixture)")


def _standard_errors(trace: dict) -> tuple[np.ndarray, np.ndarray]:
    """(SE of per-delay mean, SE of per-delay variance); requires
    ``n_per_delay``."""
    if "n_per_delay" not in trace:
        raise ValueError("trace lacks n_per_delay: use "
                         "empirical_trace / sample_streaking_counts "
                         "or a summary CSV with an n column")
    n = np.asarray(trace["n_per_delay"], dtype=float)
    v = np.asarray(trace["var_p"], dtype=float)
    if trace.get("variance_se") == "fourth_moment" and "mu4_p" in trace:
        mu4 = np.asarray(trace["mu4_p"], dtype=float)
        return np.sqrt(v / n), np.sqrt(np.maximum(mu4 - v * v * (n - 3.0) / (n - 1.0), 1e-300) / n)
    return np.sqrt(v / n), v * np.sqrt(2.0 / (n - 1.0))


def _weighted_fit(A: np.ndarray, y: np.ndarray,
                  se: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted lstsq: coefficients and parameter covariance
    (AᵀWA)^{-1}."""
    Aw = A / se[:, None]
    yw = y / se
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    cov = np.linalg.inv(Aw.T @ Aw)
    return coef, cov


# ---------------------------------------------------------------------------
# moment fits with uncertainty
# ---------------------------------------------------------------------------

def fit_moments_with_uncertainty(trace: dict) -> dict:
    """Both streaking moment fits, weighted by the per-delay standard
    errors, with delta-method propagation to the physical parameters.

    Returns estimates and standard errors for |α|, φ (first moment)
    and var_min, var_max, r, θ_s (second moment); the field-variance
    quantities are in vacuum-= ½ units.
    """
    tau, f = trace["delays"], trace["envelope"]
    w, kap = trace["omega"], trace["coupling"]
    se_m, se_v = _standard_errors(trace)

    # first moment: mean = p0 + c f cos(wt) + s f sin(wt)
    A1 = np.column_stack([f * np.cos(w * tau), f * np.sin(w * tau),
                          np.ones_like(tau)])
    (c, s, p0), C1 = _weighted_fit(A1, trace["mean_p"], se_m)
    amp = np.hypot(c, s)
    alpha = amp / (np.sqrt(2.0) * kap)
    g_a = np.array([c / amp, s / amp, 0.0]) / (np.sqrt(2.0) * kap)
    se_alpha = float(np.sqrt(g_a @ C1 @ g_a))
    phi = float(np.arctan2(-s, -c) % (2 * np.pi))
    g_p = np.array([s / amp**2, -c / amp**2, 0.0])
    se_phi = float(np.sqrt(g_p @ C1 @ g_p))

    # second moment: var - sigma0 = c0 f^2 + c2 f^2 cos2wt + s2 f^2 sin2wt
    # IRLS: weights from the MODEL variance, not the raw per-delay
    # estimates -- raw-variance weights are correlated with the noise
    # (low-fluctuation delays get inflated weight) and bias the fit
    # downward at small n (caught by the calibration suite).
    y = trace["var_p"] - trace["sigma0_sq"]
    A2 = np.column_stack([f**2, f**2 * np.cos(2 * w * tau),
                          f**2 * np.sin(2 * w * tau)])
    n_e = np.asarray(trace["n_per_delay"], dtype=float)
    se2 = np.full_like(y, max(float(np.mean(se_v)), 1e-300))
    for _ in range(3):
        (c0, c2, s2), C2 = _weighted_fit(A2, y, se2)
        v_model = np.clip(A2 @ np.array([c0, c2, s2])
                          + trace["sigma0_sq"], 1e-300, None)
        se2 = v_model * np.sqrt(2.0 / (n_e - 1.0))
    # Rayleigh debiasing: hypot(c2, s2) is biased UP under the null
    # (E|noise| > 0), which pushes var_min spuriously below vacuum.
    C_amp = C2[1:, 1:]
    a2_raw = np.hypot(c2, s2)
    a2 = float(np.sqrt(max(a2_raw**2 - np.trace(C_amp), 0.0)))
    if a2 < 1e-12 * max(abs(c0), 1e-300):
        a2_dir = max(a2_raw, 1e-300)
    else:
        a2_dir = a2_raw
    k2 = kap**2
    vmin = (c0 - a2) / k2
    vmax = (c0 + a2) / k2
    g_min = np.array([1.0, -c2 / a2_dir, -s2 / a2_dir]) / k2
    g_max = np.array([1.0, +c2 / a2_dir, +s2 / a2_dir]) / k2
    se_vmin = float(np.sqrt(g_min @ C2 @ g_min))
    se_vmax = float(np.sqrt(g_max @ C2 @ g_max))
    depth = a2 / c0 if c0 > 0 else 0.0
    r = 0.5 * np.arctanh(min(depth, 1 - 1e-15)) if depth > 0 else 0.0
    # r = 0.5 atanh(a2/c0): grad via chain rule
    d_atanh = 1.0 / (1.0 - min(depth, 1 - 1e-12) ** 2)
    g_r = 0.5 * d_atanh * np.array([-a2 / c0**2, c2 / (a2_dir * c0),
                                    s2 / (a2_dir * c0)])
    se_r = float(np.sqrt(g_r @ C2 @ g_r))
    theta = float(np.arctan2(-s2, -c2) % (2 * np.pi))
    g_t = np.array([0.0, s2 / a2_dir**2, -c2 / a2_dir**2])
    se_theta = float(np.sqrt(g_t @ C2 @ g_t))

    return {
        "alpha_abs": float(alpha), "se_alpha": se_alpha,
        "coherent_phase": phi, "se_coherent_phase": se_phi,
        "var_min": float(vmin), "se_var_min": se_vmin,
        "var_max": float(vmax), "se_var_max": se_vmax,
        "r": float(r), "se_r": se_r,
        "squeeze_phase": theta, "se_squeeze_phase": se_theta,
        "p0": float(p0),
    }


# ---------------------------------------------------------------------------
# certification with confidence
# ---------------------------------------------------------------------------

def certify_squeezing_with_confidence(
    trace: dict,
    vacuum_reference: float = 0.5,
    confidence: float = 0.95,
    n_boot: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Sub-shot-noise certification as a one-sided delta-method z test.

    H0: var_min ≥ vacuum. z = (vacuum − v̂_min)/SE; certified at the
    stated confidence iff z > z_{1−α}. Reports the p-value and the
    one-sided lower confidence bound on dB-below-shot-noise. With
    ``n_boot > 0``, adds a parametric-bootstrap cross-check
    (fraction of refits with var_min < vacuum).

    CALIBRATION: this test is anticonservative at small electron
    numbers because the Rayleigh-debiased 2ω amplitude has a heavy upper
    tail under the null (empirical size 0.09 at 300 electrons per delay
    for nominal 0.05).  It is kept as the fast design-time statistic;
    :func:`ultrafastq.expdata.certify_squeezing_calibrated` refers the same
    statistic to its parametric-bootstrap null distribution and is
    size-controlled.
    """
    fit = fit_moments_with_uncertainty(trace)
    z = (vacuum_reference - fit["var_min"]) / fit["se_var_min"]
    z_crit = norm.ppf(confidence)
    p_value = float(norm.sf(z))
    vmin_upper = fit["var_min"] + z_crit * fit["se_var_min"]
    db_lower = (10.0 * np.log10(vacuum_reference / vmin_upper)
                if vmin_upper > 0 else float("inf"))
    out = {
        "certified": bool(z > z_crit),
        "confidence": float(confidence),
        "p_value": p_value,
        "z": float(z),
        "method": "z (delta method)",
        "calibration_note": "anticonservative at small n (empirical size 0.09 at "
                            "300 electrons/delay for nominal 0.05); use "
                            "expdata.certify_squeezing_calibrated for a "
                            "size-controlled bootstrap-referred test",
        "var_min": fit["var_min"],
        "se_var_min": fit["se_var_min"],
        "db_below_shot_noise": float(
            10.0 * np.log10(vacuum_reference / fit["var_min"]))
        if fit["var_min"] > 0 else float("inf"),
        "db_lower_bound": float(db_lower),
        "fit": fit,
    }
    if n_boot > 0:
        boot = bootstrap_trace_refit(trace, n_boot=n_boot, rng=rng)
        out["bootstrap_fraction_certified"] = float(
            np.mean(boot["var_min"] < vacuum_reference))
        out["bootstrap_var_min_ci"] = (
            float(np.percentile(boot["var_min"],
                                100 * (1 - confidence))),
            float(np.percentile(boot["var_min"], 100 * confidence)))
    return out


def bootstrap_trace_refit(trace: dict, n_boot: int = 300,
                          rng: Optional[np.random.Generator] = None
                          ) -> dict:
    """Parametric bootstrap: per delay resample
    mean ~ N(m, v/n) and var ~ v·χ²_{n−1}/(n−1), refit, return the
    distributions of the physical parameters."""
    rng = rng or np.random.default_rng(0)
    n = np.asarray(trace["n_per_delay"], dtype=float)
    m0 = np.asarray(trace["mean_p"], dtype=float)
    v0 = np.asarray(trace["var_p"], dtype=float)
    keys = ("alpha_abs", "coherent_phase", "var_min", "r",
            "squeeze_phase")
    store = {k: [] for k in keys}
    for _ in range(int(n_boot)):
        bt = dict(trace)
        bt["mean_p"] = rng.normal(m0, np.sqrt(v0 / n))
        bt["var_p"] = v0 * chi2.rvs(df=n - 1, random_state=rng) \
            / (n - 1)
        fit = fit_moments_with_uncertainty(bt)
        for k in keys:
            store[k].append(fit[k])
    return {k: np.array(v) for k, v in store.items()}


def required_electrons(
    r_true: float,
    delays: np.ndarray,
    omega: float = 0.057,
    coupling: float = 0.08,
    sigma0_sq: float = 2e-4,
    squeeze_phase: float = 0.0,
    confidence: float = 0.95,
    power: float = 0.9,
    vacuum_reference: float = 0.5,
    n_max: int = 10**7,
) -> dict:
    """Inverse experiment design: electrons per delay needed to
    certify squeezing ``r_true`` at the stated confidence AND power.

    Design estimate based on the delta-method z approximation; the
    size-controlled bootstrap test of :func:`certify_squeezing_calibrated`
    has a slightly larger critical value at small n, so treat the result
    as a lower bound and confirm with :func:`power_curve`.
    Deterministic: SE(var_min) scales as 1/√n from the analytic
    weighted-fit covariance on the exact trace, so the condition
    ``(vacuum − var_min)/SE ≥ z_conf + z_power`` is solved directly.

    The fit is evaluated on the exact trace at a reference electron
    number; its Rayleigh debiasing of the 2ω amplitude depends on that
    number, so the reference is pushed into the asymptotic regime
    (``n_ref ← 100·max(n_ref, n_req)`` until the estimate is stable to 0.5 %).
    Without this the estimate is inflated whenever the requirement exceeds
    the reference — mildly at the vacuum-to-width ratio
    ``ρ = κ²/2σ₀²`` of the case studies (0.32), by orders of magnitude at
    ρ ≲ 0.02, where a fixed reference can even report the state as
    unsqueezed.  ``n_reference`` in the result is the converged reference;
    the cost scales as ``(1 + 1/ρ)²`` (:func:`ultrafastq.quantum_streaking.
    certification_regime`).
    """
    from ..quantum_streaking import streaking_trace
    from ..states import GaussianState

    st = GaussianState.squeezed_vacuum(r_true, phi=squeeze_phase / 2)
    exact = streaking_trace(st, np.asarray(delays, dtype=float),
                            omega=omega, coupling=coupling,
                            sigma0_sq=sigma0_sq)
    z_need = norm.ppf(confidence) + norm.ppf(power)
    n_ref, n_req, margin, se_needed = 1000.0, None, None, None
    for _ in range(40):
        ref = dict(exact)
        ref["n_per_delay"] = np.full(len(exact["delays"]), n_ref)
        fit = fit_moments_with_uncertainty(ref)
        margin = vacuum_reference - fit["var_min"]
        if margin <= 0:
            # the debiasing has swallowed the modulation at this reference:
            # a larger reference resolves it (or the state is unsqueezed)
            if n_ref >= 1e30:
                raise ValueError("state not squeezed below the reference")
            n_ref *= 100.0
            continue
        se_needed = margin / z_need
        n_new = n_ref * (fit["se_var_min"] / se_needed) ** 2
        if n_req is not None and abs(n_new - n_req) <= 0.005 * n_req:
            n_req = n_new
            break
        n_req = n_new
        # push the reference into the asymptotic regime, where the Rayleigh
        # correction (∝ 1/n_ref) no longer moves the fitted minimum
        n_ref = 100.0 * max(n_ref, n_new)
    n_req = max(int(np.ceil(n_req)), 30)   # Gaussian-SE validity floor
    if n_req > n_max:
        raise ValueError(f"requires {n_req} electrons/delay "
                         f"(> n_max)")
    return {
        "electrons_per_delay": n_req,
        "total_electrons": int(n_req * len(exact["delays"])),
        "margin": float(margin),
        "se_at_requirement": float(se_needed),
        "confidence": float(confidence),
        "power": float(power),
        "n_reference": float(n_ref),
        "vacuum_to_width_ratio": float(coupling**2 / (2.0 * sigma0_sq)),
    }


# ---------------------------------------------------------------------------
# click-side finite statistics
# ---------------------------------------------------------------------------

def click_witness_with_uncertainty(records: dict,
                                   confidence: float = 0.95,
                                   n_boot: int = 500,
                                   rng: Optional[np.random.Generator]
                                   = None) -> dict:
    """Q_B from measured click frequencies with a multinomial
    bootstrap CI and confidence-graded sub-binomial certification
    (Q_B upper confidence bound < 0)."""
    rng = rng or np.random.default_rng(1)
    pk = np.asarray(records["pk"], dtype=float)
    N = int(records["n_detectors"])
    n_shots = int(records["n_shots"])
    qb = sub_binomial_witness(pk, N)
    draws = rng.multinomial(n_shots, pk, size=int(n_boot)) / n_shots
    qbs = np.array([sub_binomial_witness(d, N) for d in draws])
    upper = float(np.percentile(qbs, 100 * confidence))
    return {
        "q_binomial": float(qb),
        "se_q_binomial": float(qbs.std(ddof=1)),
        "ci": (float(np.percentile(qbs, 100 * (1 - confidence))),
               upper),
        "sub_binomial_certified": bool(upper < 0.0),
        "confidence": float(confidence),
        "n_shots": n_shots,
    }
