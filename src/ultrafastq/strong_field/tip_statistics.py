# SPDX-License-Identifier: MIT
"""Electron statistics of a metal tip under a fluctuating driver, from the yield of a microscopic emission model, with
the bandwidth smoothing of the yield curve (``bandwidth_smoothed_curve``), the checks of record ``tip_emission`` and
the tungsten predictions.

**Emission.** The current per unit area J(F) of ``strong_field.metal_emission``: Yalunin, Gulde & Ropers,
PRB 84, 195426 (2011), with surface reflection. It is tabulated on a logarithmic grid of local fields F, where F is
the laser field times the tip's field enhancement. Two limits follow from it:
* weak fields: the multiphoton power law J ~ F^{2N};
* strong fields: the tunnelling limit.

**Pulse yield.** A shot of local peak field F_pk and envelope e(t) emits on average lambda = c int J(F_pk e(t)) dt
electrons (slowly varying envelope, as YGR suggest for pulses). The constant c (the emitting area) is fixed by the
stated mean electron number.

**Operating point.** The effective order k_eff(F) = d ln Y / d ln F^2 of the pulse yield falls from N in the
multiphoton regime towards the tunnelling regime. A stated effective order (e.g. a coherent-drive power law) therefore
fixes the local field at the mean intensity, ``operating_field``.

**Statistics.** Under M-mode BSV the shot intensity u (in units of the mean) is Gamma distributed with shape M/2 and
F_pk = F_op sqrt(u). The electron number is the mixed Poisson variable N | u ~ Poisson(lambda(u)), with
<lambda> = the mean electron number. ``electron_statistics`` returns:
* the distribution, the mean, the Fano factor, the electron g2 and tail probabilities;
* the same after an electron counter (``povm.counting.from_electron_counter``: efficiency, multi-hit, dark counts)
  when a detector is given.

In the multiphoton limit lambda(u) ~ u^N and the statistics reduce to the gamma-mixed Poisson law of
``expdata.nanotip_bsv_emission.electron_distribution`` (the check of this module).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

__all__ = ["stored_curve", "current_curve", "bandwidth_smoothed_curve", "pulse_yield_curve", "effective_order", "operating_fields", "operating_field",
           "electron_statistics"]

_VNM = 1 / 514.22067


#: the stored first-principles J(F) curves (docs/tip_curves.py), by metal
_STORED = {"tungsten": "tungsten_1600nm.json"}


def stored_curve(metal: str = "tungsten", *, fermi_energy_ev: float = 9.0, bandwidth: float = 0.0) -> dict:
    """A stored J(F) curve of a metal tip: the first-principles curves that
    ``docs/tip_curves.py`` computed with :func:`current_curve` and :func:`bandwidth_smoothed_curve` (tungsten,
    work function 4.5 eV, 1600 nm; Fermi energy 9 or 11 eV; relative bandwidth 0 or 0.09), in the form
    :func:`electron_statistics` takes ({"F", "J", "omega", "W", "EF"}, all in atomic units), with ``"source"``.
    Computing a curve takes about 10 s per frequency; the question ``tip_electron_statistics`` reads these.
    A curve that is not stored is refused with the ones that are."""
    import json
    from pathlib import Path
    if metal not in _STORED:
        raise ValueError(f"no stored curves for {metal!r}; stored: {sorted(_STORED)} (compute one with current_curve)")
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "tip" / _STORED[metal]
    dat = json.loads(path.read_text(encoding="utf-8"))
    key = f"EF{fermi_energy_ev:g}_bw{bandwidth:g}"
    if key not in dat["curves"]:
        raise ValueError(f"no stored {metal} curve with Fermi energy {fermi_energy_ev:g} eV and bandwidth "
                         f"{bandwidth:g}; stored: {sorted(dat['curves'])}")
    c = dat["curves"][key]
    hartree_ev = 27.211386
    return {"F": np.array(c["F"], float), "J": np.array(c["J"], float), "omega": float(dat["omega_au"]),
            "W": float(dat["W_ev"]) / hartree_ev, "EF": float(c["EF_ev"]) / hartree_ev,
            "source": f"stored ({metal}, {key}; docs/tip_curves.py)"}


@lru_cache(maxsize=32)
def current_curve(omega: float, W: float, EF: float, f_min_vnm: float = 0.3, f_max_vnm: float = 40.0, n: int = 48,
                  reflection: bool = True, n_k: int = 24) -> dict:
    """J(F) on a logarithmic grid of local fields (V/nm), from ``metal_emission.emission_current``."""
    from .metal_emission import emission_current
    F = np.geomspace(f_min_vnm, f_max_vnm, int(n)) * _VNM
    J = np.array([emission_current(float(f), omega, W, EF, n_k=int(n_k), n_extra=40 + int(6 * (f / _VNM)), reflection=reflection) for f in F])
    return {"F": F, "J": J, "omega": omega, "W": W, "EF": EF}


def bandwidth_smoothed_curve(omega: float, W: float, EF: float, rel_fwhm: float, n_freq: int = 7, **kw) -> dict:
    """J(F) averaged over a Gaussian spectrum of relative FWHM ``rel_fwhm`` (probabilists' Gauss-Hermite nodes in the
    photon energy). The n-photon channel closings smear over about n rel_fwhm omega, which makes the dips of J(F) fewer
    and shallower; it does not fix the operating point (for tungsten at 1600 nm the effective order equals 4 at 13
    local fields with and without a 9 % bandwidth). An incoherent average of single-frequency currents: multiphoton absorption that mixes spectral
    components is approximated by the current at each component's photon energy. A transform-limited 25 fs pulse at
    1600 nm has a relative bandwidth of about 9 % FWHM."""
    x, wts = np.polynomial.hermite_e.hermegauss(int(n_freq))
    wts = wts / wts.sum()
    sigma = float(rel_fwhm) * float(omega) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    curves = [current_curve(float(omega) + sigma * float(xi), W, EF, **kw) for xi in x]
    J = np.sum([wi * c["J"] for wi, c in zip(wts, curves)], axis=0)
    return {"F": curves[0]["F"], "J": J, "omega": omega, "W": W, "EF": EF, "rel_fwhm": float(rel_fwhm), "n_freq": int(n_freq)}


def _logJ(curve: dict, F: np.ndarray) -> np.ndarray:
    lf, lj = np.log(curve["F"]), np.log(np.maximum(curve["J"], 1e-300))
    x = np.log(np.maximum(F, 1e-300))
    # beyond the grid: extend with the end slopes (the multiphoton slope below, the last local slope above)
    s0 = (lj[1] - lj[0]) / (lf[1] - lf[0])
    s1 = (lj[-1] - lj[-2]) / (lf[-1] - lf[-2])
    return np.where(x < lf[0], lj[0] + s0 * (x - lf[0]), np.where(x > lf[-1], lj[-1] + s1 * (x - lf[-1]), np.interp(x, lf, lj)))


def pulse_yield_curve(curve: dict, F_peak: np.ndarray, n_env: int = 201, envelope: str = "sin2") -> np.ndarray:
    """Y(F_pk) = int J(F_pk e(t)) dt over a unit-duration envelope (sin^2 of the field, or a Gaussian of the field with
    unit intensity FWHM). Only ratios of Y enter the statistics."""
    x = np.linspace(-0.5, 0.5, int(n_env)) if envelope == "sin2" else np.linspace(-1.5, 1.5, int(n_env))
    e = np.cos(np.pi * x) ** 2 if envelope == "sin2" else np.exp(-2 * math.log(2) * x**2)   # field envelopes
    Fp = np.atleast_1d(np.asarray(F_peak, float))
    lj = _logJ(curve, np.outer(Fp, np.maximum(e, 1e-12)))
    m = lj.max(axis=1, keepdims=True)
    return np.exp(m[:, 0]) * np.trapezoid(np.exp(lj - m), x, axis=1)


def effective_order(curve: dict, F_peak: float, envelope: str = "sin2", rel: float = 0.02) -> float:
    """k_eff = d ln Y / d ln F_pk^2 of the pulse yield at F_pk."""
    a, b = pulse_yield_curve(curve, np.array([F_peak * (1 - rel), F_peak * (1 + rel)]), envelope=envelope)
    return float(math.log(b / a) / (2 * math.log((1 + rel) / (1 - rel))))


def operating_fields(curve: dict, order: float, envelope: str = "sin2", n_scan: int = 400) -> list:
    """All local peak fields at which the pulse yield's effective order crosses ``order``, scanned on a fine logarithmic
    grid and refined by bisection. The effective order is not monotonic: channel closings (YGR Fig. 4) make it
    oscillate, so a stated order can have several operating points."""
    Fs = np.geomspace(float(curve["F"][1]), float(curve["F"][-2]), int(n_scan))
    k = np.array([effective_order(curve, float(f), envelope) for f in Fs])
    roots = []
    for i in np.nonzero(np.sign(k[1:] - order) * np.sign(k[:-1] - order) < 0)[0]:
        lo, hi, klo = float(Fs[i]), float(Fs[i + 1]), float(k[i])
        for _ in range(40):
            mid = math.sqrt(lo * hi)
            km = effective_order(curve, mid, envelope)
            if (km - order) * (klo - order) > 0:
                lo, klo = mid, km
            else:
                hi = mid
        roots.append(math.sqrt(lo * hi))
    return roots


def operating_field(curve: dict, order: float, envelope: str = "sin2") -> float:
    """The highest-field crossing of ``operating_fields`` (the one on the tunnelling side of the crossover);
    ValueError if the effective order never reaches ``order``."""
    r = operating_fields(curve, order, envelope)
    if not r:
        raise ValueError(f"the effective order of this curve never equals {order}")
    return r[-1]


def electron_statistics(curve: dict, F_op: float, mean_electrons: float, n_modes: float = 1.0, *, envelope: str = "sin2",
                        n_max: int = 400, n_u: int = 4000, detector=None, tail_thresholds=(10, 30, 65)) -> dict:
    """The electron-number distribution of the tip under M-mode BSV (see the module docstring); ``detector`` is a
    ``povm.counting.from_electron_counter`` POVM applied to the emitted distribution."""
    from scipy.special import gammaln
    from scipy.stats import gamma as _gamma
    a = float(n_modes) / 2.0
    # quadrature in the probability, geometric towards the tail (the rare strong shots carry the tail)
    q = np.geomspace(1e-14, 0.5, int(n_u) // 2)
    pgrid = np.concatenate([np.linspace(1e-9, 0.5, int(n_u) // 2, endpoint=False), (1 - q)[::-1]])
    w = np.gradient(pgrid)
    w = w / w.sum()
    u = _gamma.ppf(pgrid, a, scale=1.0 / a)
    Y = pulse_yield_curve(curve, F_op * np.sqrt(np.maximum(u, 1e-30)), envelope=envelope)
    lam = Y / float(np.sum(w * Y)) * float(mean_electrons)
    n = np.arange(int(n_max) + 1)
    logp = n[None, :] * np.log(np.maximum(lam[:, None], 1e-300)) - lam[:, None] - gammaln(n + 1)[None, :]
    pmf = np.sum(w[:, None] * np.exp(logp), axis=0)
    mean_lam, m2 = float(np.sum(w * lam)), float(np.sum(w * lam**2))
    out = {"pmf": pmf, "mean": mean_lam, "fano": 1.0 + (m2 - mean_lam**2) / mean_lam, "g2": m2 / mean_lam**2,
           "tail": {int(t): float(np.sum(w * _poisson_tail(lam, int(t)))) for t in tail_thresholds},
           "effective_order_at_mean": effective_order(curve, F_op, envelope), "F_op_vnm": F_op / _VNM}
    if detector is not None:
        det = detector.apply(pmf) if hasattr(detector, "apply") else detector(pmf)
        nd = np.arange(det.size)
        md = float(np.sum(nd * det))
        out["detected"] = {"pmf": det, "mean": md, "fano": float(np.sum(nd**2 * det) - md**2) / md if md > 0 else float("nan")}
    return out


def _poisson_tail(lam: np.ndarray, t: int) -> np.ndarray:
    from scipy.special import gammainc
    return gammainc(float(t), np.maximum(lam, 1e-300)) if t > 0 else np.ones_like(lam)
