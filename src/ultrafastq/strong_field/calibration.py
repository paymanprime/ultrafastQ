# SPDX-License-Identifier: MIT
"""Rates calibrated against a higher level of the hierarchy (the hierarchy's maps ``rates/<atom>``).

A calibrated rate multiplies a base rate (``exact_static``, ``ppt_exact``, ``adk``, ``adk_p``, ``ppt_p``; see
:func:`ionization_rates.instantaneous_rate`) by a smooth correction of the local field envelope,

    Gamma_cal(t) = K(F_env(t)) Gamma_base(E(t)),    log K = natural cubic spline in log F on fixed knots,

with F_env the modulus of the analytic signal (the envelope the PPT factor uses).  K is fitted to the depletion curve
D(I) of the parent level for a stated pulse: the pulse-integrated rate Y = -ln(1 - D) of the model is matched to the
parent's in log space over the points where the curve is informative, with a penalty on the second differences of log
K at the knots (smoothness).  Outside the fitted field range K is held at its end values, and the map states its domain
(field range, wavelength, pulse length and shape); a rate used outside it carries no calibration claim.

The map is a JSON file with its provenance (parent data and their checksum, library version, date) and residuals;
``rate_model="calibrated:<name>"`` in the survival function and the SFA uses ``data/rate_calibrations/<name>.json``.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path as _Path
from typing import Optional, Sequence

import numpy as np

__all__ = ["RateCalibration", "calibrate_rates", "load_rate_calibration", "calibrated_rate", "hydrogen_3d_depletion_curve",
           "CALIBRATION_DIR", "pulse_depletion", "saturation_from_curve", "list_rate_calibrations"]

CALIBRATION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rate_calibrations")
AU_INTENSITY = 3.50944758e16
_CACHE: dict = {}


@dataclass
class RateCalibration:
    name: str
    base_model: str
    ionization_potential: float
    omega: float
    n_cycles: float
    envelope: str
    log_knots: list                       # knots in ln F (a.u.)
    log_k: list                           # ln K at the knots
    domain: dict                          # field range, wavelength, pulse
    parent: str = "atoms/3d-sae"
    metrics: dict = field(default_factory=dict)
    residuals: list = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def K(self, F_env) -> np.ndarray:
        from scipy.interpolate import CubicSpline
        x = np.log(np.maximum(np.asarray(F_env, float), 1e-300))
        xk = np.asarray(self.log_knots, float)
        sp = CubicSpline(xk, np.asarray(self.log_k, float), bc_type="natural")
        return np.exp(sp(np.clip(x, xk[0], xk[-1])))

    def to_json(self, path: Optional[str] = None) -> str:
        path = path or os.path.join(CALIBRATION_DIR, f"{self.name}.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(asdict(self), open(path, "w"), indent=1)
        return path

    @classmethod
    def from_json(cls, path: str) -> "RateCalibration":
        return cls(**json.loads(_Path(path).read_text()))


def load_rate_calibration(name: str) -> RateCalibration:
    if name not in _CACHE:
        path = os.path.join(CALIBRATION_DIR, f"{name}.json")
        if not os.path.exists(path):
            raise KeyError(f"no rate calibration {name!r} in {CALIBRATION_DIR}")
        _CACHE[name] = RateCalibration.from_json(path)
    return _CACHE[name]


def _envelope(E_t):
    from scipy.signal import hilbert
    e = np.asarray(E_t, float)
    return np.abs(hilbert(e)) if e.size > 8 else np.abs(e)


def calibrated_rate(E_t, name: str, omega: Optional[float] = None) -> np.ndarray:
    """K(F_env) Gamma_base for the calibration ``name`` (the rate model ``"calibrated:<name>"``)."""
    from .ionization_rates import instantaneous_rate
    cal = load_rate_calibration(name)
    base = instantaneous_rate(E_t, ionization_potential=cal.ionization_potential,
                              omega=cal.omega if omega is None else float(omega), model=cal.base_model)
    return base * cal.K(_envelope(E_t))


def _pulse(I_wcm2: float, omega: float, n_cycles: float, pts_per_cycle: int = 64):
    E0 = np.sqrt(float(I_wcm2) / AU_INTENSITY)
    T = n_cycles * 2 * np.pi / omega
    t = np.linspace(0.0, T, int(n_cycles * pts_per_cycle) + 1)
    return t, E0 * np.sin(np.pi * t / T) ** 2 * np.cos(omega * t)


def pulse_depletion(I_wcm2, ip: float, omega: float, n_cycles: float, model: str) -> np.ndarray:
    """Ground-state depletion 1 - exp(-int Gamma dt) of a sin^2 pulse (field envelope), for each intensity."""
    from .ionization_rates import instantaneous_rate
    out = []
    for I in np.atleast_1d(I_wcm2):
        t, E = _pulse(I, omega, n_cycles)
        g = calibrated_rate(E, model.split(":", 1)[1], omega) if model.startswith("calibrated:") else \
            instantaneous_rate(E, ionization_potential=ip, omega=omega, model=model)
        out.append(1.0 - np.exp(-np.trapezoid(g, t)))
    return np.asarray(out)


def saturation_from_curve(I_wcm2: Sequence[float], depletion: Sequence[float], level: float = 0.9) -> float:
    """The saturation intensity of a sampled depletion curve: where the depletion reaches ``level`` (90 %, the
    definition of the clamp), from ln Y = ln(-ln(1 - D)) interpolated monotonically (PCHIP) in ln I over the samples
    with 1e-6 < D < 0.9999.

    Y is the pulse-integrated rate, close to a power of the intensity, so ln Y is nearly linear in ln I and the
    interpolation holds on coarse scans. A linear interpolation of D itself in ln I does not: D(ln I) is concave near
    saturation, and on the 18-point argon and xenon scans of the native 3D TDSE runs (intensities 26 % apart) it lies
    2-3 % above this value; on a dense curve (141 points) the two agree."""
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import brentq
    I, D = np.asarray(I_wcm2, float), np.asarray(depletion, float)
    m = (D > 1e-6) & (D < 0.9999) & (I > 0)
    if m.sum() < 2:
        raise ValueError("the curve needs at least two samples with 1e-6 < depletion < 0.9999")
    order = np.argsort(I[m])
    x, y = np.log(I[m][order]), np.log(-np.log1p(-D[m][order]))
    target = np.log(-np.log1p(-float(level)))
    if not (y.min() <= target <= y.max()):
        raise ValueError(f"the curve does not reach a depletion of {level} within its samples")
    p = PchipInterpolator(x, np.maximum.accumulate(y))
    return float(np.exp(brentq(lambda v: float(p(v)) - target, x.min(), x.max(), xtol=1e-12)))


def list_rate_calibrations() -> list:
    """The calibration maps packaged with the library (``rate_model="calibrated:<name>"``), with their parent, base
    rate, pulse, domain and the source of their parent curve."""
    out = []
    for f in sorted(os.listdir(CALIBRATION_DIR)):
        if f.endswith(".json"):
            d = json.loads(_Path(os.path.join(CALIBRATION_DIR, f)).read_text())
            out.append({"name": d["name"], "base_model": d["base_model"], "ionization_potential": d["ionization_potential"],
                        "omega": d["omega"], "n_cycles": d["n_cycles"], "domain": d["domain"], "parent": d.get("parent"),
                        "source": d.get("provenance", {}).get("source") or d.get("provenance", {}).get("code"),
                        "metrics": d.get("metrics", {})})
    return out


def hydrogen_3d_depletion_curve() -> dict:
    """The 3D depletion curve of hydrogen stored with the library (Qprop 3.2, 8-cycle sin^2 field envelope at
    omega = 0.057 a.u.; ``benchmarks/data/tdse3d_hydrogen.json``) with its checksum."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "data", "tdse3d_hydrogen.json")
    raw = _Path(path).read_bytes()
    d = json.loads(raw)
    c = d["saturation"]["curve"]
    return {"I": np.array([p["I"] for p in c]), "D": np.array([p["depletion"] for p in c]),
            "I_sat": float(d["saturation"]["I_sat_ground_wcm2"]), "source": d["source"], "code": d["code"]["name"],
            "path": "benchmarks/data/tdse3d_hydrogen.json", "sha256": hashlib.sha256(raw).hexdigest()}


def calibrate_rates(I_wcm2: Sequence[float], depletion: Sequence[float], *, name: str, ionization_potential: float,
                    omega: float, n_cycles: float, base_model: str = "ppt_exact", n_knots: int = 6,
                    fit_range: tuple = (1e-4, 0.995), smoothness: float = 0.3, parent: str = "atoms/3d-sae",
                    provenance: Optional[dict] = None, I_sat_parent: Optional[float] = None) -> RateCalibration:
    """Fit K(F_env) on a base rate to a parent depletion curve (see the module docstring).  Returns the map with its
    metrics: the largest relative depletion error over 0.5-2 I_sat, the rms of ln Y over the fitted points, and the
    saturation intensity (90 % depletion) against the parent's."""
    from scipy.optimize import brentq, least_squares

    from .ionization_rates import instantaneous_rate
    I = np.asarray(I_wcm2, float)
    D = np.asarray(depletion, float)
    sel = (D > fit_range[0]) & (D < fit_range[1])
    If, Df = I[sel], D[sel]
    y_target = np.log(-np.log1p(-Df))
    # per intensity: the base rate, the envelope and the time grid (the fit only reweights them)
    pulses = []
    for Ii in If:
        t, E = _pulse(Ii, omega, n_cycles)
        pulses.append((t, instantaneous_rate(E, ionization_potential=ionization_potential, omega=omega, model=base_model),
                       np.log(np.maximum(_envelope(E), 1e-300))))
    F_lo = np.sqrt(If.min() / AU_INTENSITY) * 0.5
    F_hi = np.sqrt(If.max() / AU_INTENSITY)
    xk = np.linspace(np.log(F_lo), np.log(F_hi), int(n_knots))
    from scipy.interpolate import CubicSpline

    def model_logY(theta):
        sp = CubicSpline(xk, theta, bc_type="natural")
        out = np.empty(len(pulses))
        for k, (t, g, lf) in enumerate(pulses):
            out[k] = np.log(max(np.trapezoid(g * np.exp(sp(np.clip(lf, xk[0], xk[-1]))), t), 1e-300))
        return out

    def residual(theta):
        r = model_logY(theta) - y_target
        pen = float(smoothness) * np.diff(theta, 2)
        return np.concatenate([r, pen])

    def fit(index):
        def res_sub(theta):
            r = model_logY(theta)[index] - y_target[index]
            return np.concatenate([r, float(smoothness) * np.diff(theta, 2)])
        return least_squares(res_sub, np.zeros(len(xk)), method="lm", xtol=1e-12, ftol=1e-12).x

    theta = fit(np.arange(len(pulses)))
    # two-fold cross-validation: fit on alternate points, judge the depletion on the others (out of sample)
    cv_err = []
    if I_sat_parent is not None:
        for start in (0, 1):
            train = np.arange(start, len(pulses), 2)
            test = np.setdiff1d(np.arange(len(pulses)), train)
            th = fit(train)
            Dm = 1.0 - np.exp(-np.exp(model_logY(th)[test]))
            band = (If[test] >= 0.5 * I_sat_parent) & (If[test] <= 2.0 * I_sat_parent)
            if band.any():
                cv_err.append(float(np.max(np.abs(Dm[band] / Df[test][band] - 1.0))))
    cal = RateCalibration(name=name, base_model=base_model, ionization_potential=float(ionization_potential), omega=float(omega),
                          n_cycles=float(n_cycles), envelope="sin2 (field)", log_knots=xk.tolist(), log_k=theta.tolist(),
                          domain={"F_env_au": [float(F_lo), float(F_hi)], "omega_au": float(omega),
                                  "wavelength_nm": float(45.5634 / omega), "n_cycles": float(n_cycles),
                                  "pulse": "sin^2 field envelope", "intensity_wcm2": [float(If.min()), float(If.max())]},
                          parent=parent, provenance=dict(provenance or {}))
    # metrics against the parent
    _CACHE[name] = cal
    D_model = 1.0 - np.exp(-np.exp(model_logY(theta)))
    rel = np.abs(D_model / Df - 1.0)
    cal.residuals = [{"I": float(a), "D_parent": float(b), "D_model": float(c)} for a, b, c in zip(If, Df, D_model)]
    metrics = {"rms_lnY": float(np.sqrt(np.mean((model_logY(theta) - y_target) ** 2))), "n_points": int(If.size)}
    if I_sat_parent is not None:
        band = (If >= 0.5 * I_sat_parent) & (If <= 2.0 * I_sat_parent)
        metrics["max_rel_depletion_error_0p5_2_Isat"] = float(rel[band].max()) if band.any() else float("nan")

        def d90(Ii):
            t, E = _pulse(Ii, omega, n_cycles)
            g = instantaneous_rate(E, ionization_potential=ionization_potential, omega=omega, model=base_model)
            return 1.0 - np.exp(-np.trapezoid(g * cal.K(_envelope(E)), t)) - 0.9
        I_sat = brentq(d90, 0.2 * I_sat_parent, 5.0 * I_sat_parent, xtol=1e8, rtol=1e-8)
        metrics.update({"I_sat_model": float(I_sat), "I_sat_parent": float(I_sat_parent),
                        "I_sat_rel_error": float(I_sat / I_sat_parent - 1.0)})
        I_sat_base = brentq(lambda Ii: pulse_depletion(Ii, ionization_potential, omega, n_cycles, base_model)[0] - 0.9,
                            0.1 * I_sat_parent, 10.0 * I_sat_parent, xtol=1e8, rtol=1e-8)
        metrics["I_sat_base"] = float(I_sat_base)
        metrics["I_sat_base_rel_error"] = float(I_sat_base / I_sat_parent - 1.0)
    metrics["K_range"] = [float(np.exp(theta.min())), float(np.exp(theta.max()))]
    if cv_err:
        metrics["cv_max_rel_depletion_error_0p5_2_Isat"] = float(max(cv_err))
    cal.metrics = metrics
    return cal
