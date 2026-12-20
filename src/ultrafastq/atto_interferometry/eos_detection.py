# SPDX-License-Identifier: MIT
"""Electro-optic sampling of field fluctuations through a balanced detector.

``field_fluctuations.eos_sampling_variance`` gives the field's part of an EOS measurement (Moskalenko et al., PRL
115, 263601 (2015)): the squeezed-to-vacuum ratio R(tau) = 1 + 2aM - 2a sqrt(M(M+1)) cos(2 Omega_c tau - theta).
In a real measurement that ratio rides on the detector.

**The detected signal.** Each gate pulse of N probe photons gives a balanced difference signal whose variance, in
units of the detected shot noise eta N, is

    V(tau) = 1 + rho eta R(tau) + v_el + (eps RIN)^2 eta N,

with:
* 1, the probe's shot noise;
* rho eta R(tau), the field fluctuations. rho is the vacuum-to-shot-noise ratio of an ideal detector at the stated
  photon number; it scales with eta N l^2/w0^2 because the field term goes as (eta N)^2 and the shot noise as eta N;
* v_el, the electronic noise;
* (eps RIN)^2 eta N, the classical residual of the probe's relative intensity noise RIN after a common-mode
  rejection eps.

**The measurement chain** (``sample_eos_run``), with K pulses per delay:
1. the shot-noise level, calibrated with a relative error ``shot_noise_calibration``: a systematic bias drawn once per
   campaign;
2. a dark run of K_dark pulses that estimates v_el;
3. a vacuum reference run that gives the excess Delta_vac = s^2_vac - 1 - v_el_hat;
4. the squeezed run, giving R_hat(tau) = (s^2(tau) - 1 - v_el_hat) / Delta_vac.

Squeezing is certified when min R_hat < 1 beyond its error. The per-delay sample variance of K Gaussian signals is
V chi^2_{K-1}/(K-1), which the Monte Carlo draws directly.

**What the detector does to a certification:**
* **Classical noise never fakes a dip.** It adds the same positive variance at every delay and to the reference, so
  for a vacuum field R_hat = 1 in expectation. It does dilute a real dip.
* **A shot-noise miscalibration delta** cancels for a vacuum field but exaggerates a real dip:
  R_hat = (rho eta R - delta)/(rho eta - delta) < R for delta > 0. It is a systematic of the budget.
* **The squeezing advantage of a sensing measurement** is diluted by the shot noise: the noise per shot is
  1 + rho eta R_min + ... instead of rho eta R_min.

**The noiseless limit:** an ideal detector (eta = 1, no electronic or classical noise, exact calibration) gives
R_hat -> R(tau) of ``eos_sampling_variance``. As rho -> infinity (field noise dominant), the shot budget is that of
``applications.eos_sensing_budget``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np

__all__ = ["BalancedDetector", "detected_variance", "sample_eos_run", "certify_eos", "eos_certification_budget",
           "eos_sensing_budget_detected"]


@dataclass(frozen=True)
class BalancedDetector:
    efficiency: float = 1.0
    electronic_noise: float = 0.0            # variance per pulse, in units of the detected shot noise
    common_mode_rejection: float = 0.0       # residual imbalance eps
    laser_rin: float = 0.0                   # rms relative intensity noise of the probe per pulse
    shot_noise_calibration: float = 0.0      # relative (1-sigma) error of the shot-noise level

    def __post_init__(self):
        if not 0.0 < self.efficiency <= 1.0:
            raise ValueError("efficiency must lie in (0, 1]")
        if min(self.electronic_noise, self.common_mode_rejection, self.laser_rin, self.shot_noise_calibration) < 0:
            raise ValueError("noise parameters must be non-negative")

    @property
    def is_ideal(self) -> bool:
        return (self.efficiency == 1.0 and self.electronic_noise == 0.0 and self.common_mode_rejection == 0.0
                and self.laser_rin == 0.0 and self.shot_noise_calibration == 0.0)


def detected_variance(ratio, vacuum_to_shot: float, n_gate_photons: float, detector: Optional[BalancedDetector] = None) -> dict:
    """The per-pulse variance components (units of the detected shot noise) for the field ratio R(tau)."""
    d = detector or BalancedDetector()
    R = np.asarray(ratio, float)
    field = float(vacuum_to_shot) * d.efficiency * R
    classical = (d.common_mode_rejection * d.laser_rin) ** 2 * d.efficiency * float(n_gate_photons)
    return {"shot": 1.0, "field": field, "electronic": d.electronic_noise, "classical": classical,
            "total": 1.0 + field + d.electronic_noise + classical, "field_vacuum": float(vacuum_to_shot) * d.efficiency}


def sample_eos_run(ratio, vacuum_to_shot: float, n_gate_photons: float, pulses_per_delay: int, rng: np.random.Generator,
                   detector: Optional[BalancedDetector] = None, dark_pulses: Optional[int] = None,
                   reference_pulses: Optional[int] = None, calibration_bias: Optional[float] = None) -> dict:
    """One measurement campaign (see the module docstring): the estimated ratio R_hat(tau) and its pieces.
    ``calibration_bias`` overrides the campaign's shot-noise calibration error (drawn from the detector's
    ``shot_noise_calibration`` otherwise).  ``dark_pulses`` and ``reference_pulses`` (default: the pulses per delay)
    are returned with the run, so that :func:`certify_eos` uses them; without them the
    certification took the pulses per delay for the reference and dark-run errors whatever the campaign used."""
    d = detector or BalancedDetector()
    K = int(pulses_per_delay)
    Kd = int(dark_pulses or K)
    Kr = int(reference_pulses or K)
    comp = detected_variance(ratio, vacuum_to_shot, n_gate_photons, d)
    vac = detected_variance(np.ones(1), vacuum_to_shot, n_gate_photons, d)
    s2 = comp["total"] * rng.chisquare(K - 1, size=np.size(comp["total"])) / (K - 1)
    s2_ref = float(vac["total"][0] * rng.chisquare(Kr - 1) / (Kr - 1))
    v_el_hat = float(d.electronic_noise * rng.chisquare(Kd - 1) / (Kd - 1)) if d.electronic_noise > 0 else 0.0
    if calibration_bias is None:
        calibration_bias = float(rng.normal(0.0, d.shot_noise_calibration)) if d.shot_noise_calibration > 0 else 0.0
    shot_hat = 1.0 + calibration_bias
    excess = s2 - shot_hat - v_el_hat
    delta_vac = s2_ref - shot_hat - v_el_hat
    return {"ratio_hat": excess / delta_vac, "excess": excess, "delta_vac": delta_vac, "s2": s2, "s2_ref": s2_ref,
            "electronic_hat": v_el_hat, "calibration_bias": calibration_bias, "pulses_per_delay": K,
            "reference_pulses": Kr, "dark_pulses": Kd}


def _design(tau, mod_freq):
    t = np.asarray(tau, float)
    return np.column_stack([np.ones_like(t), np.cos(mod_freq * t), np.sin(mod_freq * t)])


def _fit_minimum(y, se, A):
    """Weighted fit of c0 + c2 cos + s2 sin; the minimum c0 - |(c2, s2)| with the amplitude's Rayleigh bias removed,
    its delta-method error from the fit covariance, the coefficients and the fit covariance."""
    Aw = A / se[:, None]
    beta = np.linalg.lstsq(Aw, y / se, rcond=None)[0]
    C = np.linalg.inv(Aw.T @ Aw)
    a = float(np.hypot(beta[1], beta[2]))
    a_deb = float(np.sqrt(max(a * a - np.trace(C[1:, 1:]), 0.0)))
    g = np.array([1.0, -beta[1] / max(a, 1e-300), -beta[2] / max(a, 1e-300)])
    return float(beta[0] - a_deb), float(np.sqrt(g @ C @ g)), beta, C


@lru_cache(maxsize=4)
def _null_normals(m: int, seed: int) -> np.ndarray:
    """2**m x 4 standard normal points for :func:`_vertex_null_z`: a scrambled Sobol sequence mapped through the
    normal quantile, computed once per ``(m, seed)`` (read-only).  Quasi-random points give the 95 % critical value
    to about 0.003 with 2**15 points, where as many pseudo-random draws give it to about 0.012."""
    from scipy.stats import norm, qmc
    u = qmc.Sobol(d=4, scramble=True, seed=seed).random_base2(m)
    x = norm.ppf(np.clip(u, 1e-15, 1.0 - 1e-15))
    x.setflags(write=False)
    return x


def _vertex_null_z(cov, reference_error: float, dark_error: float, n_null: int = 32768, seed: int = 0) -> np.ndarray:
    """The statistic ``z`` of :func:`certify_eos` for a vacuum field (R = 1 at every delay, what classical noise
    gives), from the fit covariance ``cov`` of the coefficients, the relative error of the vacuum reference (common to
    all delays: it scales every R_hat, so it shifts the fitted mean) and the dark run's error term, with the same
    Rayleigh-debiased amplitude and error as the test, at ``n_null`` quasi-random points (rounded up to a power of
    two; :func:`_null_normals`).  A vacuum field is the vertex of the classical family (R_min >= 1) and its least
    favourable member: there the debiased amplitude is never negative, so the fitted minimum is biased low."""
    C = np.asarray(cov, dtype=float)
    w, V = np.linalg.eigh(C)
    normals = _null_normals(max(int(np.ceil(np.log2(max(int(n_null), 2)))), 8), int(seed))
    u = normals[:, :3] @ (V * np.sqrt(np.maximum(w, 0.0))).T
    u[:, 0] += float(reference_error) * normals[:, 3]
    a = np.hypot(u[:, 1], u[:, 2])
    a_deb = np.sqrt(np.maximum(a**2 - np.trace(C[1:, 1:]), 0.0))
    safe = np.where(a > 0, a, 1.0)
    g1, g2 = -u[:, 1] / safe, -u[:, 2] / safe
    var_fit = (C[0, 0] + 2.0 * (g1 * C[0, 1] + g2 * C[0, 2]) + g1**2 * C[1, 1] + 2.0 * g1 * g2 * C[1, 2]
               + g2**2 * C[2, 2])
    rmin = 1.0 + u[:, 0] - a_deb
    var = var_fit + (rmin * reference_error) ** 2 + ((1.0 - rmin) * dark_error) ** 2
    return (1.0 - rmin) / np.sqrt(np.maximum(var, 1e-300))


def certify_eos(run: dict, tau, modulation_frequency: float, confidence: float = 0.95, *, critical: str = "vertex",
                n_null: int = 32768, seed: int = 0) -> dict:
    """Certification of a sub-vacuum minimum from one campaign, by a fit of the expected modulation at
    ``modulation_frequency`` (2 Omega_c) over all delays, as the streaking certification does. The minimum of the
    per-delay estimates must not be used: over many delays it lies far below the true minimum (a look-elsewhere
    bias), and it certifies a vacuum field about half of the time.

    The error combines the fit's (the independent per-delay variances, chi-square errors) with the two terms common to
    all delays: the vacuum reference scales every R_hat, and the dark run shifts every one. The error is statistical:
    a campaign cannot see its own shot-noise calibration bias (``eos_certification_budget`` lists it).

    Validity: R_hat is a ratio, so the delta method needs the vacuum excess to be known to better than about 10 %.
    Beyond that the spread is heavy-tailed (3.8 times the predicted error when the excess is known to 28 %); such a run
    is flagged as reference-limited and not certified.

    Critical value.  ``z = (1 - R_min)/se`` is not normal for a vacuum field, for two reasons: the debiased amplitude
    is never negative, so the fitted minimum is biased low; and the reference enters ``se`` at the fitted minimum
    (R_min times its relative error), so a low minimum also gets a smaller error.  Both shift ``z`` up.  The default
    ``critical="vertex"`` takes the critical value (and the p-value) from the distribution of ``z`` for a vacuum field,
    the least favourable member of the classical family, computed from the run's own fit covariance and reference and
    dark-run errors (``n_null`` quasi-random points, ``seed``; :func:`_vertex_null_z`).  Measured false-certification
    rates at a nominal 0.05 (8000 vacuum campaigns each, s.e. 0.0024; 64 delays x 1e6 pulses, vacuum excess 2 % of the
    shot noise): 0.048 through the noisy detector of record ``detector_metrology`` (0.050 in its 3000 campaigns), 0.051
    through an ideal detector (16000 campaigns), 0.052 through the record's realistic one; 0.043 for a classical
    modulation with its minimum at the vacuum level; 0.0085 +- 0.0011 at a nominal 0.01.  ``critical="normal"``
    takes the normal quantile, whose rates in the same campaigns are 0.056-0.057, 0.080, 0.081, 0.067 and 0.025: the
    record's 5.7 % with it understates the excess, which is largest for a clean detector."""
    from scipy.stats import norm
    if critical not in ("vertex", "normal"):
        raise ValueError("critical must be 'vertex' or 'normal'")
    K = run["pulses_per_delay"]
    Kr = run.get("reference_pulses", K)
    Kd = run.get("dark_pulses", K)
    dv = run["delta_vac"]
    se_i = run["s2"] * np.sqrt(2.0 / (K - 1)) / abs(dv)
    rmin, se_fit, _, C = _fit_minimum(run["ratio_hat"], se_i, _design(tau, modulation_frequency))
    rel_ref = float(run["s2_ref"] * np.sqrt(2.0 / (Kr - 1)) / abs(dv))
    dark = float(run["electronic_hat"] * np.sqrt(2.0 / (Kd - 1)) / abs(dv))
    se_ref = rmin * rel_ref
    se_dark = abs(1 - rmin) * dark
    se = float(np.sqrt(se_fit**2 + se_ref**2 + se_dark**2))
    z = float((1.0 - rmin) / se)
    z_crit_normal = float(norm.ppf(confidence))
    floor = float("nan")
    if critical == "vertex":
        z_null = _vertex_null_z(C, rel_ref, dark, n_null, seed)
        z_crit = float(np.quantile(z_null, float(confidence)))
        p_value = float((np.sum(z_null >= z) + 1.0) / (z_null.size + 1.0))
        floor = float(1.0 / (z_null.size + 1.0))       # the smallest p the null sample resolves
    else:
        z_crit, p_value = z_crit_normal, float(norm.sf(z))
    limited = rel_ref > 0.1
    return {"ratio_min": rmin, "se": se, "z": z, "certified": bool(z > z_crit and not limited),
            "z_critical": z_crit, "critical": critical, "p_value": p_value, "z_critical_normal": z_crit_normal,
            "p_value_normal": float(norm.sf(z)), "confidence": float(confidence),
            "se_fit": se_fit, "se_reference": float(se_ref), "se_dark": float(se_dark), "reference_relative_error": rel_ref,
            "reference_limited": bool(limited), "p_value_floor": floor}


def eos_certification_budget(ratio, vacuum_to_shot: float, n_gate_photons: float, pulses_per_delay: int, tau,
                             modulation_frequency: float, detector: Optional[BalancedDetector] = None, confidence: float = 0.95,
                             *, critical: str = "vertex") -> dict:
    """The predicted certification of :func:`certify_eos`: the fitted minimum's statistical error (the fit over the
    delays with the expected chi-square errors, the vacuum reference and the dark run) and the shot-noise calibration
    systematic, as a uq budget; the pulses per delay needed for the statistical z to reach the critical value, with
    this detector and with an ideal one.

    The critical value is the test's (``critical``, as in :func:`certify_eos`): with the default ``"vertex"`` it is the
    quantile of ``z`` for a vacuum field at the predicted errors of these pulses per delay (``z_critical``; it changes
    slowly with the noise level). The pulses needed assume a vacuum reference good to the test's 10 % validity limit;
    ``reference_limited`` says whether a reference run of the stated pulses is.

    Classical noise (the imbalance residual) stays in the measured vacuum excess, as in :func:`sample_eos_run`: the
    budget predicts the diluted ratio (rho eta R + classical)/(rho eta + classical) that the chain estimates, with the
    errors relative to that excess. For the record's realistic detector that moved the fitted minimum only from 0.363 to
    0.360 (0.5 % of the dip). For its noisy detector, which dilutes the minimum to 0.987, it reported a reference error
    of 20 %, flagged as limited, where the chain's is 0.4 %."""
    from scipy.stats import norm

    from ..uq import Budget, Contribution, UncertainValue
    if critical not in ("vertex", "normal"):
        raise ValueError("critical must be 'vertex' or 'normal'")
    d = detector or BalancedDetector()
    R = np.asarray(ratio, float)
    A = _design(tau, modulation_frequency)
    K = float(pulses_per_delay)

    def stat(dd):
        comp = detected_variance(R, vacuum_to_shot, n_gate_photons, dd)
        vac = detected_variance(np.ones(1), vacuum_to_shot, n_gate_photons, dd)
        dv = float(vac["field"][0] + vac["classical"])          # the vacuum excess the chain measures
        y = (comp["field"] + comp["classical"]) / dv             # the ratio it estimates: classical noise dilutes R
        se_i = comp["total"] * np.sqrt(2 / (K - 1)) / dv
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        Aw = A / se_i[:, None]
        C = np.linalg.inv(Aw.T @ Aw)
        a = float(np.hypot(beta[1], beta[2]))
        g = np.array([1.0, -beta[1] / max(a, 1e-300), -beta[2] / max(a, 1e-300)])
        rmin = float(beta[0] - a)
        se_fit = float(np.sqrt(g @ C @ g))
        rel = float(vac["total"][0]) * np.sqrt(2 / (K - 1)) / dv
        dark = dd.electronic_noise * np.sqrt(2 / (K - 1)) / dv
        return rmin, se_fit, float(rmin * rel), float(abs(1 - rmin) * dark), dv, C, float(rel), float(dark)

    def z_critical(dd):
        if critical == "normal":
            return float(norm.ppf(confidence))
        _, _, _, _, _, C, rel, dark = stat(dd)
        return float(np.quantile(_vertex_null_z(C, rel, dark), float(confidence)))

    rmin, se_fit, se_ref, se_dark, dv, _, rel_ref, _ = stat(d)
    rmin0, f0, r0, k0, _, _, _, _ = stat(BalancedDetector())
    se_cal = float(abs(rmin - 1) / dv * d.shot_noise_calibration)
    se_stat = float(np.sqrt(se_fit**2 + se_ref**2 + se_dark**2))
    se_ideal = float(np.sqrt(f0**2 + r0**2 + k0**2))
    budget = Budget((Contribution("pulses: the fit over the delays", "statistical", se_fit, se_fit),
                     Contribution("pulses: the vacuum reference (common to all delays)", "statistical", se_ref, se_ref),
                     Contribution("dark run: the electronic noise (common to all delays)", "statistical", se_dark, se_dark),
                     Contribution("shot-noise calibration (systematic; an over-estimated level exaggerates a dip)", "model", se_cal, se_cal)))
    z = (1 - rmin) / se_stat if rmin < 1 else 0.0
    zc, zc_ideal = z_critical(d), z_critical(BalancedDetector())
    return {"ratio_min": UncertainValue(rmin, budget, label="fitted R_min"), "se_statistical": se_stat, "se_calibration": se_cal,
            "reference_relative_error": rel_ref, "reference_limited": bool(rel_ref > 0.1),
            "z_expected": float(z), "z_critical": zc, "critical": critical,
            "pulses_needed": float(K * (zc / z) ** 2) if z > 0 else float("inf"),
            "pulses_needed_ideal_detector": float(K * (zc_ideal * se_ideal / (1 - rmin0)) ** 2) if rmin0 < 1 else float("inf")}


def eos_sensing_budget_detected(signal_per_sigma: float, vacuum_to_shot: float, n_gate_photons: float = 1e8, squeeze_M: float = 0.0,
                                detector: Optional[BalancedDetector] = None, confidence: float = 0.95, power: float = 0.9,
                                **eos_kwargs) -> dict:
    """``applications.eos_sensing_budget`` with the detector: the noise per shot, in units of the vacuum field noise,
    is (1 + rho eta R_min + v_el + classical)/(rho eta) instead of R_min, so the squeezing advantage is diluted by the
    shot noise. As rho -> infinity with an ideal detector it is the undetected budget."""
    from scipy.stats import norm

    from .field_fluctuations import eos_sampling_variance
    d = detector or BalancedDetector()
    out = eos_sampling_variance(n_gate_photons, squeeze_M=squeeze_M, **eos_kwargs)
    rmin = float(out["ratio_min"]) if squeeze_M > 0 else 1.0
    comp = detected_variance(np.array([rmin, 1.0]), vacuum_to_shot, n_gate_photons, d)
    noise = float(comp["total"][0]) / float(comp["field_vacuum"])          # per-shot noise in vacuum-field units
    noise_vac = float(comp["total"][1]) / float(comp["field_vacuum"])
    z = norm.ppf(confidence) + norm.ppf(power)
    n_unit = (z / float(signal_per_sigma)) ** 2
    return {"shots_required": int(np.ceil(n_unit * noise)), "shots_vacuum_gate": int(np.ceil(n_unit * noise_vac)),
            "advantage": float(noise_vac / noise), "advantage_undetected": float(1.0 / rmin), "noise_per_shot": noise,
            "variance_ratio": rmin}
