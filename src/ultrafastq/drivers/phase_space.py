# SPDX-License-Identifier: MIT
"""Phase-space states of the drivers: ``Driver.phase_space(mean_E0, omega, ...)`` returns a ``phasespace.GaussianState``
with a ``qo_core.FieldMap``.

Conventions: amplitudes in photon units; ``nbar`` is the normally ordered mean photon number of the pulse (all modes);
the field per unit amplitude is eps = mean_E0 / (2 sqrt(nbar)), so the normally ordered mean of the squared peak field
of the fundamental envelope is mean_E0^2; the carrier is cos(w t + cep) for the x quadrature.

| driver | modes | state |
|---|---|---|
| CoherentDriver | one, sin^2 envelope | coherent, alpha_0 = sqrt(nbar) (real) |
| BSVDriver(M), degenerate | M envelope-weighted temporal modes (as the trajectory level) | squeezed vacuum per mode, nbar/M each (or nbar lambda_k with ``mode_weights``), anti-squeezed along x |
| BSVDriver(M), twin beam | the same | thermal per mode (one arm of a twin beam), nbar/M each (or nbar lambda_k) |
| ThermalDriver | one | thermal |
| AmplitudeSqueezedDriver(r, nbar) | one | displaced squeezed, squeezed along the (real) mean |
| PhaseSqueezedDriver(r, nbar) | one | displaced squeezed, squeezed across the mean |

``mode_weights`` gives a multimode BSV driver unequal Schmidt weights lambda_k (normalized to one; the
mode number of the intensity law is then the participation number 1 / sum lambda_k^2), and
:func:`multimode_phase_space` turns any multimode Gaussian state of the library's quadrature convention (for example
the Schmidt modes of ``bsv_source``, with their correlations) into a driver state on the same temporal modes.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = ["driver_phase_space", "multimode_phase_space", "schmidt_weights"]


def schmidt_weights(mode_weights: Optional[Sequence[float]], n_modes: int) -> np.ndarray:
    """The normalized Schmidt weights of ``n_modes`` modes (equal when ``mode_weights`` is None)."""
    if mode_weights is None:
        return np.full(int(n_modes), 1.0 / int(n_modes))
    w = np.asarray(mode_weights, float).reshape(-1)
    if w.size != int(n_modes) or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError(f"mode_weights must be {int(n_modes)} non-negative numbers with a positive sum")
    return w / w.sum()


def _temporal_envelopes(t_total: float, M: int):
    from .ensemble_sampling import temporal_modes

    def sin2(t):
        return np.sin(np.pi * np.clip(np.asarray(t, float) / t_total, 0.0, 1.0)) ** 2
    if M == 1:
        return (sin2,)
    modes = temporal_modes(t_total, M)
    return tuple((lambda t, k=k: np.asarray(modes(np.asarray(t, float)))[k]) for k in range(M))


def multimode_phase_space(state, mean_E0: float, omega: float, *, n_cycles: float = 8.0, cep: float = 0.0, envelopes=None,
                          label: str = "multimode Gaussian driver"):
    """A driver state from a multimode Gaussian ``state`` (``mean``, ``cov`` in the library's quadrature convention:
    a ``gaussian_multimode.MultimodeGaussianState``): mode k on the k-th envelope-weighted temporal mode of the
    trajectory level (or ``envelopes``), with the field per unit amplitude eps = mean_E0 / (2 sqrt(nbar)), nbar the
    state's total mean photon number, as for the other drivers."""
    from ..phasespace import from_quadratures
    from ..qo_core import FieldMap
    st = from_quadratures(state.mean, state.cov)
    nbar = float(np.sum(st.nbar))
    if nbar <= 0:
        raise ValueError("the state holds no photons")
    t_total = n_cycles * 2 * np.pi / omega
    envs = tuple(envelopes) if envelopes is not None else _temporal_envelopes(t_total, st.n_modes)
    if len(envs) != st.n_modes:
        raise ValueError(f"{len(envs)} envelopes for {st.n_modes} modes")
    eps = float(mean_E0) / (2.0 * np.sqrt(nbar))
    fm = FieldMap(float(omega), float(t_total), envs, tuple([eps] * st.n_modes), float(cep))
    out = from_quadratures(state.mean, state.cov, fm, label)
    object.__setattr__(out, "meta", {"nbar_total": nbar, "mean_E0": float(mean_E0), "driver": "multimode Gaussian",
                                     "n_modes": st.n_modes})
    return out


def driver_phase_space(driver, mean_E0: float, omega: float, *, n_cycles: float = 8.0, nbar: float = 1e12, cep: float = 0.0,
                       mode_weights: Optional[Sequence[float]] = None):
    from ..phasespace import coherent, displaced_squeezed, product, squeezed_vacuum, squeezing_for_nbar, thermal
    from ..qo_core import FieldMap
    from .sources import AmplitudeSqueezedDriver, BSVDriver, CoherentDriver, PhaseSqueezedDriver, ThermalDriver
    if nbar <= 0:
        raise ValueError("nbar must be positive")
    t_total = n_cycles * 2 * np.pi / omega
    eps = float(mean_E0) / (2.0 * np.sqrt(float(nbar)))

    def sin2(t):
        return np.sin(np.pi * np.clip(np.asarray(t, float) / t_total, 0.0, 1.0)) ** 2

    def single(state_fn, label):
        fm = FieldMap(float(omega), float(t_total), (sin2,), (eps,), float(cep))
        st = state_fn(fm)
        object.__setattr__(st, "meta", {**st.meta, "nbar_total": float(nbar), "mean_E0": float(mean_E0), "driver": label})
        return st

    if mode_weights is not None and not isinstance(driver, BSVDriver):
        raise ValueError("mode_weights apply to a multimode BSVDriver")
    if isinstance(driver, BSVDriver):
        from .sources import temporal_mode_layout
        M, mode_weights = temporal_mode_layout(driver, None, mode_weights)   # a fractional mode number needs weights
        envs = _temporal_envelopes(t_total, M)
        fm = FieldMap(float(omega), float(t_total), envs, tuple([eps] * M), float(cep))
        lam = schmidt_weights(mode_weights, M)
        per = float(nbar) * lam if mode_weights is not None else np.full(M, float(nbar) / M)   # nbar / M for equal weights
        if getattr(driver, "statistics", "degenerate") == "twin_beam":
            st = thermal(per, fm, label=f"BSV twin-beam arm, {M} modes")
        else:
            st = product([squeezed_vacuum(squeezing_for_nbar(p)) for p in per], fm, label=f"BSV, {M} modes")
        meta = {"nbar_total": float(nbar), "mean_E0": float(mean_E0), "driver": "BSVDriver", "n_modes": M}
        if mode_weights is not None:
            meta.update({"schmidt_weights": lam.tolist(), "participation_number": float(1.0 / np.sum(lam**2))})
        object.__setattr__(st, "meta", meta)
        return st
    if isinstance(driver, CoherentDriver):
        return single(lambda fm: coherent(np.sqrt(nbar), fm), "CoherentDriver")
    if isinstance(driver, ThermalDriver):
        return single(lambda fm: thermal(nbar, fm), "ThermalDriver")
    if isinstance(driver, AmplitudeSqueezedDriver):
        r = float(driver.r)
        a0 = np.sqrt(max(float(nbar) - np.sinh(r) ** 2, 0.0))
        return single(lambda fm: displaced_squeezed(a0, r, 0.0, fm), "AmplitudeSqueezedDriver")
    if isinstance(driver, PhaseSqueezedDriver):
        r = float(driver.r)
        a0 = np.sqrt(max(float(nbar) - np.sinh(r) ** 2, 0.0))
        return single(lambda fm: displaced_squeezed(a0, r, np.pi, fm), "PhaseSqueezedDriver")
    raise NotImplementedError(f"{type(driver).__name__} has no phase-space representation yet")
