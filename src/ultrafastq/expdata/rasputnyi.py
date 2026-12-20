# SPDX-License-Identifier: MIT
"""The Rasputnyi et al. 2024 Source Data (Nat. Phys. 20, 1960; CC BY 4.0) with a model-based single-shot response .

Fig. 3 gives, for H4-H7 of 6 um x-cut Mg:LN, the harmonic yield against the pump peak intensity for a coherent pump
(a-d) and against the mean peak intensity for single-mode BSV (e-h), in arbitrary units.

**The single-shot response.** A coherent shot has a fixed intensity, so the coherent curves are the single-shot
response. Each is fitted with a saturating power law, log Y = log a + p log I - log(1 + (I/I_s)^p).

**The BSV prediction.** The average of the single-shot response over the chi-square law of single-mode BSV, with
two allowances:
* a free yield offset per harmonic, because the panels are in arbitrary units and the two pulses differ in duration
  (25 fs BSV, 70 fs coherent);
* a factor kappa on the saturation intensity of the BSV shots, shared by all harmonics.

The duration ratio alone would give kappa of about 2.8, if saturation follows the fluence. For a saturating power law,
rescaling the BSV intensity axis is the same as rescaling I_s up to an offset, so kappa equally measures a
calibration mismatch between the two intensity axes.

**Result** (``joint_fit``):
* each harmonic alone prefers kappa = 8.7, 11.6 and 4.8 (H4-H6), with residuals 0.06-0.11 decades against
  0.27-0.42 at kappa = 1;
* a shared kappa = 7.5 leaves 0.09-0.17 decades;
* H7 is not reproduced at any kappa (0.21 decades). Its coherent response is an unsaturated power law of order 2.0,
  and BSV averaging keeps a power law's exponent, while the BSV curve is steeper.

The BSV axis reaches 13.6 TW/cm^2, above the 3 TW/cm^2 damage threshold. Divided by kappa = 7.5 it would end near
1.8 TW/cm^2, which favours a calibration mismatch between the axes over a physical saturation shift alone.
"""
from __future__ import annotations

import os

import numpy as np

__all__ = ["load_fig3", "fit_coherent", "bsv_prediction", "joint_fit"]

_FILES = {4: ("fig3a", "fig3e"), 5: ("fig3b", "fig3f"), 6: ("fig3c", "fig3g"), 7: ("fig3d", "fig3h")}


def _dir():
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "benchmarks", "data", "rasputnyi2024")


def load_fig3() -> dict:
    """{q: {"coherent": (I, Y), "bsv": (I_mean, Y_mean)}} from the packaged Source Data (TW/cm^2, arbitrary units), read
    from the uqdata dataset ``rasputnyi2024``."""
    from .uqdata import load_dataset
    ds = load_dataset("rasputnyi2024")
    out = {}
    for q in _FILES:
        a, b = ds.data[f"coherent_H{q}_yield"], ds.data[f"bsv_H{q}_yield"]
        out[q] = {"coherent": (np.asarray(a.axes["peak_intensity"]["values"], float), np.asarray(a.values, float)),
                  "bsv": (np.asarray(b.axes["peak_intensity"]["values"], float), np.asarray(b.values, float))}
    return out


def _model(I, la, p, lIs):
    return la + p * np.log10(I) - np.log10(1 + (np.asarray(I, float) / 10**lIs) ** p)


def fit_coherent(I, Y) -> dict:
    from scipy.optimize import least_squares
    I, Y = np.asarray(I, float), np.asarray(Y, float)
    r = least_squares(lambda th: _model(I, *th) - np.log10(Y), x0=[np.log10(Y[0]) - 3 * np.log10(I[0]), 3.0, 0.2],
                      bounds=([-20, 0.5, -1.5], [20, 12, 3]))
    return {"log_a": float(r.x[0]), "p": float(r.x[1]), "I_s": float(10 ** r.x[2]), "rms_decades": float(np.sqrt(np.mean(r.fun**2))),
            "saturates_in_range": bool(10 ** r.x[2] < 10 * np.max(I))}


def bsv_prediction(I_mean, fit: dict, kappa: float = 1.0, n_quad: int = 120) -> np.ndarray:
    """log10 of the mean single-shot response under single-mode BSV (chi-square of one degree of freedom), with the
    saturation intensity scaled by ``kappa``; no offset. Generalized Gauss-Laguerre quadrature with alpha = -1/2 builds
    the law's 1/sqrt singularity into the rule, so power-law moments are exact (<u^3> = 15)."""
    from scipy.special import roots_genlaguerre
    x, wq = roots_genlaguerre(int(n_quad), -0.5)          # int x^{-1/2} e^{-x} f dx: the chi-square(1) law with u = 2x
    u = 2 * x
    w = wq / wq.sum()
    Y = 10 ** _model(np.outer(np.asarray(I_mean, float), u), fit["log_a"], fit["p"], np.log10(fit["I_s"] * float(kappa)))
    return np.log10(Y @ w)


def joint_fit(kappas=None, harmonics=(4, 5, 6, 7)) -> dict:
    """Per-harmonic and shared best kappa, the residuals in decades (offsets fitted in closed form), and the coherent
    fits."""
    data = load_fig3()
    fits = {q: fit_coherent(*data[q]["coherent"]) for q in harmonics}
    ks = np.geomspace(0.3, 300, 241) if kappas is None else np.asarray(kappas, float)

    def res(k, q):
        Ib, Yb = data[q]["bsv"]
        pred = bsv_prediction(Ib, fits[q], k)
        r = np.log10(Yb) - pred
        return r - r.mean()
    per = {}
    for q in harmonics:
        rr = [float(np.sqrt(np.mean(res(k, q) ** 2))) for k in ks]
        i = int(np.argmin(rr))
        per[q] = {"kappa": float(ks[i]), "rms": rr[i], "rms_kappa_1": float(np.sqrt(np.mean(res(1.0, q) ** 2)))}
    tot = [float(np.sqrt(np.mean(np.concatenate([res(k, q) for q in harmonics]) ** 2))) for k in ks]
    i = int(np.argmin(tot))
    shared = {"kappa": float(ks[i]), "rms_total": tot[i],
              "rms_per_harmonic": {q: float(np.sqrt(np.mean(res(ks[i], q) ** 2))) for q in harmonics},
              "rms_at_duration_ratio": float(np.sqrt(np.mean(np.concatenate([res(70 / 25, q) for q in harmonics]) ** 2)))}
    return {"coherent_fits": fits, "per_harmonic": per, "shared": shared,
            "bsv_axis_max_tw_cm2": float(max(np.max(data[q]["bsv"][0]) for q in harmonics))}
