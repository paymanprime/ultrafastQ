# SPDX-License-Identifier: MIT
"""Attosecond quantum-optical spectroscopy: high harmonics in solids driven by entangled photon pairs
(Lyu, Sun, Yi, Li, Liu, He, Gong, Ivanov & Liu, arXiv:2604.06707).

Driving HHG in a solid with a two-mode squeezed vacuum transfers the driver's photon correlations into the XUV and,
more usefully, makes them a *probe*: single-shot measurements of harmonics up to the tenth order show strong
bunching whose g⁽²⁾ first grows and then falls with harmonic order, and that turn tracks the change of microscopic
emission mechanism.  In the non-degenerate configuration the harmonics keep the quantum-induced correlations, seen
as a wavelength-resolved second-order cross-correlation map.

The library already contains everything the effect rests on, and this module joins it up.  A harmonic of local
nonlinearity n_q responds to the driver's intensity as S_q ∝ I^{n_q} (`strong_field.local_nonlinearity`), and a
driver with gamma-distributed intensity of shape M has ⟨I^k⟩/⟨I⟩^k = Γ(M+k)/(Γ(M)M^k), so

    g⁽²⁾_q = ⟨S_q²⟩/⟨S_q⟩² = Γ(M + 2n_q) Γ(M) / Γ(M + n_q)²,
    g⁽²⁾(q, q′) = Γ(M + n_q + n_{q′}) Γ(M) / [Γ(M + n_q) Γ(M + n_{q′})].

M = ½ is bright squeezed vacuum (a Gaussian field amplitude, so a chi-squared intensity: g⁽²⁾ = 3 at n = 1),
M = 1 thermal light, M → ∞ a coherent driver with no bunching at all.  Two things follow that make the paper's
claim operational rather than descriptive:

* **g⁽²⁾ is strictly increasing in n_q at fixed M.**  A non-monotonic g⁽²⁾ across harmonic order therefore *cannot*
  come from the driver statistics; it must come from a non-monotonic effective nonlinearity, i.e. from a change of
  emission mechanism.  That is the content of "the bunching tracks the microscopic mechanism", and
  :func:`effective_nonlinearity_from_g2` inverts a measured g⁽²⁾ into the nonlinearity that produced it.
* **The cross-correlation map is bunched only if the two driving modes share their fluctuation.**  For a two-mode
  squeezed vacuum the signal and idler intensities are perfectly correlated, so the map exceeds one everywhere; for
  independent drivers of the same brightness it is identically one (:func:`cross_correlation_map`).

:func:`sbe_nonlinearity_scan` reads n_q straight off the library's own semiconductor-Bloch engine, so the predicted
g⁽²⁾ curve comes from the solid's band structure rather than from a fit: the perturbative low orders climb with
n_q ≈ q, and the plateau saturates, which is exactly where the measured g⁽²⁾ turns over.

Not modelled: the single-shot detection statistics and spectrometer response behind the published maps, and any
back-action of the emission on the driver (the branch picture of `qhhg.bsv_driven_tls` holds the driver fixed)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln

DRIVER_MODES = {"bsv": 0.5, "squeezed": 0.5, "thermal": 1.0, "coherent": float("inf")}


def driver_shape(kind: str = "bsv") -> float:
    """Gamma shape M of the driver's intensity distribution: ½ for (bright) squeezed vacuum, 1 for thermal light,
    infinite for a coherent driver."""
    try:
        return float(DRIVER_MODES[str(kind).lower()])
    except KeyError as exc:
        raise ValueError(f"unknown driver {kind!r}; choose from {sorted(DRIVER_MODES)}") from exc


def _log_moment_ratio(k: float, modes: float) -> float:
    """log[⟨I^k⟩/⟨I⟩^k] = log Γ(M+k) − log Γ(M) − k log M, zero in the coherent limit."""
    if not np.isfinite(modes):
        return 0.0
    m = float(modes)
    return float(gammaln(m + k) - gammaln(m) - k * np.log(m))


def harmonic_g2(nonlinearity: float, modes: float | str = "bsv") -> float:
    """g⁽²⁾ of a harmonic whose intensity follows S ∝ I^{n}: Γ(M+2n)Γ(M)/Γ(M+n)².  Equals the central binomial
    coefficient C(2n, n) for thermal light and (4n−1)!!/((2n−1)!!)² for squeezed vacuum."""
    m = driver_shape(modes) if isinstance(modes, str) else float(modes)
    n = float(nonlinearity)
    return float(np.exp(_log_moment_ratio(2 * n, m) - 2 * _log_moment_ratio(n, m)))


def effective_nonlinearity_from_g2(g2: float, modes: float | str = "bsv", *, bracket=(1e-3, 60.0)) -> dict:
    """Invert a measured g⁽²⁾ into the effective nonlinearity that produced it — the microscopic quantity the
    measurement is a probe of.  g⁽²⁾ is strictly increasing in n, so the inverse is unique."""
    m = driver_shape(modes) if isinstance(modes, str) else float(modes)
    target = float(g2)
    lo, hi = bracket
    if harmonic_g2(lo, m) > target:
        return {"nonlinearity": float("nan"), "g2": target, "modes": m, "note": "below the single-photon value"}
    while harmonic_g2(hi, m) < target and hi < 1e3:
        hi *= 2.0
    n = float(brentq(lambda x: harmonic_g2(x, m) - target, lo, hi, xtol=1e-10))
    return {"nonlinearity": n, "g2": target, "modes": m, "monotonic_inverse": True}


def cross_correlation_map(nonlinearities: Sequence[float], modes: float | str = "bsv", *,
                          correlated: bool = True) -> dict:
    """Wavelength-resolved second-order cross-correlation g⁽²⁾(q, q′) of the harmonic set.  With a shared driver
    fluctuation (the two-mode squeezed vacuum of the non-degenerate configuration) it is
    Γ(M+n+n′)Γ(M)/[Γ(M+n)Γ(M+n′)] and exceeds one everywhere; for independent drivers it is identically one."""
    m = driver_shape(modes) if isinstance(modes, str) else float(modes)
    n = np.asarray(nonlinearities, float)
    if not correlated:
        g = np.ones((n.size, n.size))
    else:
        g = np.array([[np.exp(_log_moment_ratio(a + b, m) - _log_moment_ratio(a, m) - _log_moment_ratio(b, m))
                       for b in n] for a in n])
    return {"nonlinearities": n, "map": g, "modes": m, "correlated": bool(correlated),
            "diagonal": np.diag(g), "symmetric": bool(np.allclose(g, g.T)),
            "min": float(g.min()), "max": float(g.max())}


def sbe_nonlinearity_scan(orders: Sequence[int], *, e0: float = 0.0015, omega: float = 0.02, rel: float = 0.3,
                          n_fields: int = 7, half_width: float = 0.4, n_k: int = 48, n_cycles: float = 6.0,
                          pts_per_cycle: int = 80, sbe_kwargs: Optional[dict] = None) -> dict:
    """Effective nonlinearity n_q = d ln S_q / d ln I of each harmonic, read off the library's semiconductor-Bloch
    engine: the yield is integrated over a window around each order and fitted against log intensity (I ∝ E₀²) at
    ``n_fields`` driving strengths.  The fit's standard error is returned with it, because the harmonic-by-harmonic
    slope of a solid-state spectrum is genuinely noisy — the plateau's interference structure moves with the field.
    The robust content is the trend: n_q tracks the order itself at the lowest orders and falls below it in the
    plateau, which is the change of emission mechanism."""
    from ..theory import sbe_spectrum
    kw = dict(n_k=int(n_k), n_cycles=float(n_cycles), pts_per_cycle=int(pts_per_cycle),
              harmonic_max=float(max(orders)) + 2.0)
    kw.update(sbe_kwargs or {})
    fields = float(e0) * np.linspace(1 - float(rel), 1 + float(rel), int(n_fields))
    spectra = []
    for f in fields:
        eta, sp = sbe_spectrum(E0=float(f), omega=float(omega), **kw)
        spectra.append((np.asarray(eta, float), np.asarray(sp, float)))
    eta = spectra[0][0]
    log_i = 2.0 * np.log(fields)
    n_eff, errs = [], []
    for q in orders:
        m = np.abs(eta - float(q)) < float(half_width)
        y = np.log(np.maximum(np.array([s[1][m].sum() for s in spectra]), 1e-300))
        coef, cov = np.polyfit(log_i, y, 1, cov=True)
        n_eff.append(float(coef[0]))
        errs.append(float(np.sqrt(max(cov[0, 0], 0.0))))
    q_arr = np.asarray(orders, float)
    n_arr = np.asarray(n_eff)
    ratio = n_arr / q_arr
    return {"orders": q_arr, "nonlinearity": n_arr, "standard_error": np.asarray(errs), "ratio_to_order": ratio,
            "fields": fields, "low_order_ratio": float(ratio[q_arr <= 4].mean()),
            "plateau_ratio": float(ratio[q_arr >= 6].mean()),
            "note": "n_q below the order in the plateau"}


def mechanism_label(order: float, nonlinearity: float, *, tolerance: float = 0.35) -> str:
    """Which mechanism the effective nonlinearity points at: ``perturbative`` when n_q tracks the order itself,
    ``saturated`` when it falls well below, ``superperturbative`` when it exceeds the order."""
    q, n = float(order), float(nonlinearity)
    if n > q * (1 + tolerance):
        return "superperturbative"
    if n < q * (1 - tolerance):
        return "saturated"
    return "perturbative"


def g2_spectrum(orders: Sequence[int], *, modes: float | str = "bsv", nonlinearities: Optional[Sequence[float]] = None,
                **scan_kwargs) -> dict:
    """Predicted g⁽²⁾ against harmonic order for a given driver, from the effective nonlinearities (supplied, or
    scanned from the Bloch engine), beside the perturbative reference that assumes n_q = q.

    The reference climbs without bound; the curve built from the engine's own nonlinearities does not, because the
    plateau saturates.  Since g⁽²⁾ is strictly increasing in n at fixed driver statistics, that loss of monotonicity
    in *order* can only come from the emission mechanism — which is what the measurement is a probe of."""
    if nonlinearities is None:
        scan = sbe_nonlinearity_scan(orders, **scan_kwargs)
        n = scan["nonlinearity"]
    else:
        scan = None
        n = np.asarray(nonlinearities, float)
    q = np.asarray(orders, float)
    g2 = np.array([harmonic_g2(ni, modes) for ni in n])
    ref = np.array([harmonic_g2(qi, modes) for qi in q])
    peak = int(np.argmax(g2))
    return {"orders": q, "nonlinearity": n, "g2": g2, "perturbative_reference": ref, "scan": scan,
            "peak_order": float(q[peak]), "monotonic": bool(np.all(np.diff(g2) > 0)),
            "reference_monotonic": bool(np.all(np.diff(ref) > 0)),
            "labels": [mechanism_label(qi, ni) for qi, ni in zip(q, n)],
            "note": "g2 is strictly increasing in the nonlinearity, so a turnover in order is a change of mechanism"}


__all__ = ["DRIVER_MODES", "cross_correlation_map", "driver_shape", "effective_nonlinearity_from_g2", "g2_spectrum",
           "harmonic_g2", "mechanism_label", "sbe_nonlinearity_scan"]
