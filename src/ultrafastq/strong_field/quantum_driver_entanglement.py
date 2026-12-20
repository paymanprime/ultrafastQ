# SPDX-License-Identifier: MIT
"""Electron-light entanglement under a quantum driver.

**One electron.** After ionization the joint state is sum_p c(p) |p> |alpha + delta(p)> (Rivera-Dean et al., Phys.
Rev. A 106, 063705 (2022); ``strong_field.ati_light_entanglement``). The shift has two parts:
* photon absorption, -n(p)/(2|alpha|) with n(p) = (p^2/2 + Ip + Up)/omega;
* the electron's current, i kappa p, with kappa = sqrt(2 pi/(omega^3 V)) for a mode of volume V, independent of the
  driver's amplitude.

The light's entropy is that of the mixture of the shifted coherent states. For small shifts its purity is
sum w_i w_j exp(-|d_i - d_j|^2) ~ 1 - 2 lambda with lambda = Var(delta), so

    S_1 ~ lambda (1 - ln lambda)        (:func:`small_shift_entropy`, the check of the Gram computation).

For any physical mode (V of a cubic wavelength or more) the current part dominates: kappa ~ 1e-4 at 800 nm, while the
absorption part is ~1e-5 at |alpha| ~ 1e6 and varies little with p. The per-electron entanglement is then set by the
mode, the same in every shot, whether the driver is coherent or BSV.

**Many electrons.** N_e independent electrons in a shot displace the light by a sum of independent shifts. For small
spread the light is a thermal-like mixture with mean photon number n = N_e lambda and entropy
g(n) = (n + 1) ln(n + 1) - n ln n. For two balanced directions (lambda = Delta^2/4) this is the estimate of
``physical_entanglement``.

**A quantum driver** changes the number of electrons per shot, N_e(u) = N_at eta(<I> u), over the driver's intensity
law; the shot-averaged entropy is E_u[g(N_e(u) lambda)]. Two effects compete:
* g is concave, so the fluctuations of N_e lower the average below g of the mean (Jensen);
* BSV produces more electrons on average, because eta is convex in the intensity.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .ati_light_entanglement import ati_weights, entanglement_entropy, light_displacements

__all__ = ["small_shift_entropy", "electron_entanglement", "many_electron_entropy", "driver_averaged_entropy"]

_AU_I = 3.50944758e16


def small_shift_entropy(weights, displacements) -> float:
    """lambda (1 - ln lambda) with lambda the weighted variance of the complex shifts."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    d = np.asarray(displacements, complex)
    lam = float(w @ np.abs(d - w @ d) ** 2)
    return float(lam * (1 - np.log(lam))) if lam > 0 else 0.0


def electron_entanglement(amplitude: float, *, kappa: float, intensity_wcm2: float, Ip: float, omega: float, width: float = 1.0,
                          asymmetry: float = 0.0, n_p: int = 201) -> dict:
    """The per-electron entanglement over a model photoelectron distribution: the exact Gram entropy, the small-shift
    form, lambda = Var(delta), and the two parts of the shift separately."""
    p = np.linspace(-4 * width, 4 * width, int(n_p))
    w = ati_weights(p, width=width, asymmetry=asymmetry)
    up = float(intensity_wcm2) / _AU_I / (4 * omega**2)
    d = light_displacements(p, amplitude, current_coupling=kappa, ionization_potential=Ip, ponderomotive=up, omega=omega)
    lam = float(w @ np.abs(d - w @ d) ** 2)
    d_abs = light_displacements(p, amplitude, current_coupling=0.0, ionization_potential=Ip, ponderomotive=up, omega=omega)
    lam_abs = float(w @ np.abs(d_abs - w @ d_abs) ** 2)
    return {"entropy": entanglement_entropy(w, d)["entropy"], "small_shift": small_shift_entropy(w, d), "lambda": lam,
            "lambda_absorption": lam_abs, "lambda_current": float(kappa**2 * (w @ (p - w @ p) ** 2))}


def many_electron_entropy(n_electrons, lam: float) -> np.ndarray:
    """g(N_e lambda), the entropy of the light against N_e independent electrons (thermal-like spread)."""
    n = np.asarray(n_electrons, float) * float(lam)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 0, (n + 1) * np.log1p(n) - n * np.log(np.where(n > 0, n, 1.0)), 0.0)


def driver_averaged_entropy(ionization_fn: Callable, lam: float, *, n_atoms: float, mean_intensity_wcm2: float, n_modes: float = 1.0,
                            n_nodes: int = 400, tail: float = 1e-9) -> dict:
    """E_u[g(N_e(u) lambda)] over the M-mode BSV law against the coherent driver at the same mean intensity, with the
    mean number of electrons per shot in both cases and g of the BSV mean (the Jensen bound)."""
    from ..ensembles.estimators import GammaIntensityLaw
    law = GammaIntensityLaw(1.0, float(n_modes))
    qq = np.geomspace(float(tail), 0.5, int(n_nodes) // 2)
    pr = np.concatenate([np.linspace(1e-9, 0.5, int(n_nodes) // 2, endpoint=False), (1 - qq)[::-1]])
    w = np.gradient(pr)
    w = w / w.sum()
    u = law.ppf(pr)
    ne = float(n_atoms) * np.asarray(ionization_fn(float(mean_intensity_wcm2) * u), float)
    ne_coh = float(n_atoms) * float(np.asarray(ionization_fn(np.array([float(mean_intensity_wcm2)])), float)[0])
    s = many_electron_entropy(ne, lam)
    mean_ne = float(w @ ne)
    return {"bsv_entropy": float(w @ s), "coherent_entropy": float(many_electron_entropy(ne_coh, lam)),
            "jensen_bound": float(many_electron_entropy(mean_ne, lam)), "bsv_mean_electrons": mean_ne, "coherent_electrons": ne_coh,
            "n_modes": float(n_modes)}
